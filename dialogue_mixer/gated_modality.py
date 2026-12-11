"""Input-conditioned gate on the existing signed M-axis residual."""
import torch

from .model import StaticModalityMixing


class GatedSignedModalityMixing(StaticModalityMixing):
    """Only nine new scalars per block; no added feature projection.

    The factor 2*sigmoid makes a zero gate matrix exactly preserve the original
    update. It scales the aggregate signed Value mixture, not individual edges.
    """

    def __init__(self, config):
        super().__init__(config)
        self.gate_weight = torch.nn.Parameter(torch.zeros(3, 3))

    def forward(self, value, available, uncertainty):
        x = self.norm(value) * available.unsqueeze(-1)
        allowed = available.unsqueeze(-1) & available.unsqueeze(-2)
        route = self.mixer.weight.expand(*value.shape[:2], 3, 3) * allowed
        gate_route = self.gate_weight.expand_as(route) * allowed
        gate = 2 * torch.sigmoid(gate_route @ x)
        update = (route @ self.value(x)) * gate
        return (value + self.dropout(update)) * available.unsqueeze(-1), route
