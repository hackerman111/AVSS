import torch
from torch import nn
from torchvision.models import resnet18
from torchvision.models.resnet import BasicBlock


class VideoEncoder(nn.Module):
    def __init__(self, checkpoint_path):
        super().__init__()
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, 64, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False),
            nn.BatchNorm3d(64),
            nn.SiLU(),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)),
        )
        self.trunk = resnet18(weights=None)
        self.trunk.conv1 = self.trunk.bn1 = self.trunk.relu = nn.Identity()
        self.trunk.maxpool = self.trunk.fc = nn.Identity()
        for block in self.trunk.modules():
            if isinstance(block, BasicBlock):
                block.relu = nn.SiLU()

        if checkpoint_path is not None:
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=True
            )
            self.load_state_dict(
                {
                    name: value
                    for name, value in checkpoint["model_state_dict"].items()
                    if name.startswith(("frontend3D.", "trunk."))
                }
            )
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, video):
        if video.ndim == 3 and video.shape[-1] == 512:
            return video.to(self.frontend3D[0].weight.dtype)
        if video.ndim != 4 or video.shape[-2:] != (96, 96):
            raise ValueError(
                "Expected mouth crops of shape [B, T, 96, 96] or embeddings [B, T, 512]"
            )

        batch_size, frames = video.shape[:2]
        video = video[:, None, :, 4:-4, 4:-4].to(self.frontend3D[0].weight.dtype)
        video = (video / 255.0 - 0.421) / 0.165
        features = self.frontend3D(video).transpose(1, 2).flatten(0, 1)
        return self.trunk(features).reshape(batch_size, frames, 512)
