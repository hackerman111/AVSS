from src.model.video_encoder import VideoEncoder

__all__ = [
    "AVSSModel",
    "VideoEncoder",
]


def __getattr__(name):
    if name == "AVSSModel":
        from src.model.avss_model import AVSSModel

        return AVSSModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
