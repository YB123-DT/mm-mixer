"""Optional local temporal branch, parallel to the unchanged L-axis attention."""
import torch
from torch import nn
import torch.nn.functional as F

from .model import SpeakerTemporalMixing


class CausalDepthwiseTemporalMixing(SpeakerTemporalMixing):
    """Add shared-modality, per-channel k3 convolution of masked L pre-LN inputs."""

    def __init__(self, config):
        super().__init__(config)
        # The experiment must not change later backbone/classifier initialization.
        with torch.random.fork_rng(devices=[]):
            self.local_conv = nn.Conv1d(config.dim, config.dim, kernel_size=3,
                                        groups=config.dim, bias=False)
        nn.init.zeros_(self.local_conv.weight)

    def _residual(self, value, update, available):
        b, length, modalities, d = value.shape
        # Reuse the attention's pre-LN; mask after its affine transform so a
        # missing history position cannot contribute even with nonzero LN bias.
        normalized = self.norm(value) * available.unsqueeze(-1)
        local = normalized.permute(0, 2, 3, 1).reshape(b * modalities, d, length)
        local = self.local_conv(F.pad(local, (2, 0)))
        local = local.reshape(b, modalities, d, length).permute(0, 3, 1, 2)
        # Preserve the original shared dropout, optional modality ablation and
        # residual/output mask. Convolution never reads the attention output.
        return super()._residual(value, update + local, available)
