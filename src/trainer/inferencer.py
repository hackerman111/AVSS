from pathlib import Path

import soundfile as sf
import torch
from tqdm.auto import tqdm

from src.metrics.complexity import profile_complexity
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Inferencer(BaseTrainer):
    """
    Inferencer (Like Trainer but for Inference) class

    The class is used to process data without
    the need of optimizers, writers, etc.
    Required to evaluate the model on the dataset, save predictions, etc.
    """

    def __init__(
        self,
        model,
        config,
        device,
        dataloaders,
        save_path,
        metrics=None,
        batch_transforms=None,
        skip_model_load=False,
    ):
        """
        Initialize the Inferencer.

        Args:
            model (nn.Module): PyTorch model.
            config (DictConfig): run config containing inferencer config.
            device (str): device for tensors and model.
            dataloaders (dict[DataLoader]): dataloaders for different
                sets of data.
            save_path (str): path to save model predictions and other
                information.
            metrics (dict): dict with the definition of metrics for
                inference (metrics[inference]). Each metric is an instance
                of src.metrics.BaseMetric.
            batch_transforms (dict[nn.Module] | None): transforms that
                should be applied on the whole batch. Depend on the
                tensor name.
            skip_model_load (bool): if False, require the user to set
                pre-trained checkpoint path. Set this argument to True if
                the model desirable weights are defined outside of the
                Inferencer Class.
        """
        assert (
            skip_model_load or config.inferencer.get("from_pretrained") is not None
        ), "Provide checkpoint or set skip_model_load=True"

        self.config = config
        self.cfg_trainer = self.config.inferencer

        self.device = device

        self.model = model
        self.batch_transforms = batch_transforms

        # define dataloaders
        self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}

        # path definition

        self.save_path = Path(save_path) if save_path is not None else None
        self.output_offset = 0
        self.sample_rate = self.cfg_trainer.get("sample_rate", 16000)

        # define metrics
        self.metrics = metrics
        if self.metrics is not None:
            self.evaluation_metrics = MetricTracker(
                *[m.name for m in self.metrics["inference"]],
                writer=None,
            )
        else:
            self.evaluation_metrics = None
        self.has_ground_truth = False

        if not skip_model_load:
            # init model
            self._from_pretrained(config.inferencer.get("from_pretrained"))

    def run_inference(self):
        """
        Run inference on each partition.

        Returns:
            part_logs (dict): part_logs[part_name] contains logs
                for the part_name partition.
        """
        part_logs = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs
        complexity_logs = self._inference_complexity()
        if complexity_logs:
            part_logs["complexity"] = complexity_logs
        return part_logs

    def _inference_complexity(self):
        settings = self.cfg_trainer.get("complexity", {})
        if not settings.get("enabled", False):
            return {}

        batch = self._complexity_batch()
        if batch is None:
            return {}

        return profile_complexity(
            self.model,
            batch,
            audio_seconds=batch["mix"].shape[-1] / self.sample_rate,
            checkpoint_path=getattr(
                self, "checkpoint_path", self.cfg_trainer.get("from_pretrained")
            ),
            n_warmup=settings.get("n_warmup", 10),
            n_iters=settings.get("n_iters", 50),
        )

    def _part_save_dir(self, part):
        if len(self.evaluation_dataloaders) == 1:
            return self.save_path
        return self.save_path / part

    def process_batch(self, batch_idx, batch, metrics, part):
        """
        Run batch through the model, compute metrics, and
        save predictions to disk.

        Save directory is defined by save_path in the inference
        config and current partition.

        Args:
            batch_idx (int): the index of the current batch.
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type
                of the partition (train or inference).
            part (str): name of the partition. Used to define proper saving
                directory.
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform)
                and model outputs.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        can_amp = (
            self.cfg_trainer.get("use_amp", True)
            and torch.device(self.device).type == "cuda"
            and torch.cuda.get_device_capability(self.device)[0] >= 8
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=can_amp):
            outputs = self.model(**batch)
        batch.update(outputs)
        batch = self.prepare_avss_batch(batch)

        if metrics is not None and batch.get("target") is not None:
            # without the ground truth there is nothing to compare against,
            # and n weights each batch by its size: the last batch of a
            # partition is usually smaller than the rest
            self.has_ground_truth = True
            batch_size = batch["target"].shape[0]
            for met in self.metrics["inference"]:
                metrics.update(met.name, met(**batch), n=batch_size)

        batch_size = batch["estimate"].shape[0]
        save_predictions = self.cfg_trainer.get(
            "save_predictions", self.save_path is not None
        )
        if save_predictions and self.save_path is not None:
            # save s1/<mix name>.wav and s2/<mix name>.wav, cropped to the unpadded length
            estimates = batch["estimate"].detach().float().cpu()
            lengths = batch.get("audio_length")
            speaker_dirs = [self._part_save_dir(part) / f"s{k + 1}" for k in range(2)]
            for speaker_dir in speaker_dirs:
                speaker_dir.mkdir(exist_ok=True, parents=True)

            for i in range(batch_size):
                length = int(lengths[i]) if lengths is not None else None
                name = Path(batch["mix_path"][i]).stem + ".wav"
                for k, speaker_dir in enumerate(speaker_dirs):
                    wav = estimates[i, k, :length].numpy()
                    peak = float(abs(wav).max())
                    if peak > 1e-8:
                        wav = wav / peak * 0.95
                    sf.write(speaker_dir / name, wav, self.sample_rate)

        self.output_offset += batch_size

        return batch

    def _inference_part(self, part, dataloader):
        """
        Run inference on a given partition and save predictions

        Args:
            part (str): name of the partition.
            dataloader (DataLoader): dataloader for the given partition.
        Returns:
            logs (dict): metrics, calculated on the partition.
        """

        self.is_train = False
        self.model.eval()

        self.has_ground_truth = False
        self.output_offset = 0
        if self.evaluation_metrics is not None:
            self.evaluation_metrics.reset()

        # create Save dir
        save_predictions = self.cfg_trainer.get(
            "save_predictions", self.save_path is not None
        )
        if save_predictions and self.save_path is not None:
            self._part_save_dir(part).mkdir(exist_ok=True, parents=True)

        with torch.inference_mode():
            for batch_idx, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                batch = self.process_batch(
                    batch_idx=batch_idx,
                    batch=batch,
                    part=part,
                    metrics=self.evaluation_metrics,
                )

        if self.evaluation_metrics is None or not self.has_ground_truth:
            return {}
        return self.evaluation_metrics.result()
