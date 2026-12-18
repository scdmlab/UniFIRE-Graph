"""Run the notebook baselines with the same observed suffixes as V6.

The training worker supplies the namespace from queue_v2.init() and slices
the input to the observed L days. Only SwinUNETR requires MONAI and einops.
"""
from torch import nn
from torch.nn import functional as F


class _ObservedHistory(nn.Module):
    """Keep the cutoff day fixed in the two channel-stacked architectures."""

    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, image, terrain):
        batch, days, channels, height, width = image.shape
        if days not in (1, 2, 3, 5, 8, 10) or channels != 8:
            raise ValueError("Expected 1, 2, 3, 5, 8 or 10 observed days with eight bands")
        if terrain.shape != (batch, 3, height, width):
            raise ValueError("Expected three aligned static channels per sample")

        # The notebook stacks 10 x 8 channels before appending terrain for
        # U-Net and SwinUNETR. ConvLSTM must update only on actual observations.
        if self.network.kind in ("unet", "swinunetr") and days < 10:
            image = F.pad(image, (0, 0, 0, 0, 0, 0, 10 - days, 0))
        return self.network(image, terrain)


def build(kind, c):
    """Construct one trainable V1 baseline with seven logits for every length."""
    if kind not in ("unet", "convlstm", "swinunetr"):
        raise ValueError(f"Unsupported baseline: {kind}")
    if (c["T"], c["K"]) != (10, 5):
        raise ValueError("V6 comparisons require a 10-day history and five forecast days")
    return _ObservedHistory(c["Unified"](kind))
