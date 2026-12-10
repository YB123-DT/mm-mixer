"""Label-free, speaker-indexed causal belief propagation (N2)."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class SpeakerIndexedTransition(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.transition_same = nn.Parameter(torch.zeros(classes, classes))
        self.transition_diff = nn.Parameter(torch.zeros(classes, classes))

    @staticmethod
    def _message(previous, transition):
        # Reduce contiguous previous-class rows, so equal transition columns
        # use the same reduction kernel (including non-multiple-of-four C=7).
        terms = (F.log_softmax(previous, dim=-1).unsqueeze(-2)
                 + transition.transpose(-1, -2)).contiguous()
        message = torch.logsumexp(terms, dim=-1)
        # Gauge fixing removes a class-independent constant; probabilities and
        # CE are unchanged. At zero initialization the residual is exactly zero.
        return message - message[..., :1]

    def forward(self, emissions, valid, speakers):
        if (emissions.ndim != 3 or valid.shape != emissions.shape[:2]
                or speakers.shape[:2] != valid.shape
                or emissions.size(-1) != self.transition_same.size(0)):
            raise ValueError("expected emissions[B,L,C], valid[B,L], speakers[B,L,S]")
        valid = valid.bool()
        b, length, classes = emissions.shape
        count = speakers.size(-1)
        state = emissions.new_zeros(b, count, classes)
        seen = torch.zeros(b, count, dtype=torch.bool, device=emissions.device)
        previous = emissions.new_zeros(b, classes)
        previous_speaker = torch.zeros(b, dtype=torch.long, device=emissions.device)
        has_previous = torch.zeros(b, dtype=torch.bool, device=emissions.device)
        outputs = []
        for t in range(length):
            active = valid[:, t]
            speaker = speakers[:, t].argmax(-1)
            selected = speaker[:, None, None].expand(-1, 1, classes)
            last_same = state.gather(1, selected).squeeze(1)
            use_same = seen.gather(1, speaker[:, None]).squeeze(1) & active
            use_diff = has_previous & (previous_speaker != speaker) & active
            belief = emissions[:, t] + self._message(last_same, self.transition_same) * use_same[:, None]
            belief = belief + self._message(previous, self.transition_diff) * use_diff[:, None]
            belief = belief * active[:, None]
            outputs.append(belief)
            update = F.one_hot(speaker, count).bool() & active[:, None]
            state = torch.where(update[..., None], belief[:, None, :], state)
            seen = seen | update
            previous = torch.where(active[:, None], belief, previous)
            previous_speaker = torch.where(active, speaker, previous_speaker)
            has_previous = has_previous | active
        return torch.stack(outputs, dim=1) if length else emissions
