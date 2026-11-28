import warnings
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate

from src.datasets.data_utils import get_dataloaders
from src.trainer import Inferencer
from src.utils.init_utils import (
    compile_model,
    configure_torch_backends,
    set_random_seed,
)

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="inference")
def main(config):
    """
    Main script for inference. Instantiates the model, metrics, and
    dataloaders. Runs Inferencer to calculate metrics and (or)
    save predictions.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.inferencer.seed)
    configure_torch_backends(
        deterministic=config.inferencer.get("deterministic", False)
    )

    if config.inferencer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.inferencer.device

    # setup data_loader instances
    # batch_transforms should be put on device
    dataloaders, batch_transforms = get_dataloaders(config, device)

    # build model architecture, then print to console
    if config.model.get("video_encoder") is not None:
        config.model.video_encoder.checkpoint_path = None
    model = instantiate(config.model).to(device)
    if config.inferencer.get("compile", False):
        model = compile_model(model)
    print(model)

    # get metrics
    metrics = {"inference": []}
    for metric_config in config.metrics.get("inference", []):
        metrics["inference"].append(
            instantiate(metric_config)
        )

    # save_path for model predictions
    save_path = None
    if (
        config.inferencer.get("save_predictions", True)
        and config.inferencer.get("save_path") is not None
    ):
        save_path = Path(config.inferencer.save_path).expanduser()
        if not save_path.is_absolute():
            save_path = Path(hydra.utils.get_original_cwd()) / save_path
        save_path.mkdir(exist_ok=True, parents=True)

    inferencer = Inferencer(
        model=model,
        config=config,
        device=device,
        dataloaders=dataloaders,
        batch_transforms=batch_transforms,
        save_path=save_path,
        metrics=metrics,
        skip_model_load=False,
    )

    logs = inferencer.run_inference()

    for part in logs.keys():
        for key, value in logs[part].items():
            full_key = part + "_" + key
            print(f"    {full_key:15s}: {value}")


if __name__ == "__main__":
    main()
