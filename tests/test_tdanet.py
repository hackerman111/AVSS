import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from src.utils.io_utils import ROOT_PATH


@pytest.mark.parametrize(
    ("config_name", "mix_shape", "expected_shape"),
    [
        ("baseline", (2, 1, 1025), (2, 1, 1025)),
        ("inference", (1, 1), (1, 1, 1)),
    ],
)
def test_tdanet_waveform_contract(config_name, mix_shape, expected_shape):
    with initialize_config_dir(
        version_base=None, config_dir=str(ROOT_PATH / "src/configs")
    ):
        config = compose(config_name=config_name, overrides=["model=tdanet"])

    torch.manual_seed(0)
    model = instantiate(config.model)
    mix = torch.randn(mix_shape)
    if config_name == "inference":
        model.eval()
        with torch.inference_mode():
            outputs = model(mix=mix)
    else:
        s1 = torch.randn_like(mix)
        batch = {"mix": mix, "s1": s1, "s2": mix - s1}
        outputs = model(**batch)
        loss = instantiate(config.loss_function)(**batch, **outputs)["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )

    assert outputs.keys() == {"predict1", "predict2"}
    for prediction in outputs.values():
        assert prediction.shape == expected_shape
        assert torch.isfinite(prediction).all()
