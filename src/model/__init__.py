from src.model.baseline_model import BaselineModel
from src.model.video_encoder import VideoEncoder

__all__ = [
    "AVSSModel",
    "BaselineModel",
    "VideoEncoder",
]


def __getattr__(name):
    if name == "AVSSModel":
        from src.model.avss_model import AVSSModel

        return AVSSModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
