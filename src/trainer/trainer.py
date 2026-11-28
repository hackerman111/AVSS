import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    def process_batch(self, batch, metrics: MetricTracker):
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)

        metric_funcs = (
            self.metrics["train"] if self.is_train else self.metrics["inference"]
        )
        if self.is_train:
            self.optimizer.zero_grad(set_to_none=True)

        # bf16 autocast only on Ampere+ GPUs
        can_amp = (
            self.cfg_trainer.get("use_amp", True)
            and torch.device(self.device).type == "cuda"
            and torch.cuda.get_device_capability(self.device)[0] >= 8
        )

        # the aux output is only needed while the freq-domain loss term is active
        need_aux = self.is_train and (
            not hasattr(self.criterion, "lambda_weight")
            or self.criterion.lambda_weight(self._last_epoch) > 0.0
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=can_amp):
            outputs = self.model(**batch, return_aux=need_aux)
            batch.update(outputs)
            all_losses = self.criterion(**batch, epoch=self._last_epoch)
            batch.update(all_losses)

        if self.is_train:
            batch["loss"].backward()
            grad_norm = self._clip_grad_norm()
            self.optimizer.step()
            if self.lr_scheduler is not None and not isinstance(
                self.lr_scheduler, ReduceLROnPlateau
            ):
                self.lr_scheduler.step()
            if grad_norm is not None:
                batch["grad_norm"] = grad_norm

        with torch.no_grad():
            batch = self.prepare_avss_batch(batch)
            batch_size = batch["target"].shape[0]
            for met in metric_funcs:
                val = (
                    met.compute_tensor(**batch)
                    if hasattr(met, "compute_tensor")
                    else met(**batch)
                )
                metrics.update(met.name, val, n=batch_size)

        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].detach())

        return batch

    def _evaluation_epoch(self, epoch, part, dataloader):
        logs = super()._evaluation_epoch(epoch, part, dataloader)
        if part == "val" and isinstance(self.lr_scheduler, ReduceLROnPlateau):
            self.lr_scheduler.step(logs["loss"])
        return logs

    def _log_batch(self, batch_idx, batch, mode="train"):
        self.log_audio(**batch)

    def log_audio(
        self,
        mix,
        estimate,
        target=None,
        examples_to_log=3,
        **batch,
    ):
        sample_rate = self.config.writer.get("audio_sample_rate", 16000)
        n_examples = min(examples_to_log, estimate.shape[0])

        for i in range(n_examples):
            self.writer.add_audio(
                f"mix_{i}", mix[i].detach().cpu().flatten(), sample_rate
            )
            for k in range(estimate.shape[1]):
                self.writer.add_audio(
                    f"estimate_{i}_s{k + 1}",
                    estimate[i, k].detach().cpu(),
                    sample_rate,
                )
                if target is not None:
                    self.writer.add_audio(
                        f"target_{i}_s{k + 1}",
                        target[i, k].detach().cpu(),
                        sample_rate,
                    )
