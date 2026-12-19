
from __future__ import annotations

import torch


def connect_auxiliary_parameters(inputs_embeds, *modules):
    """Expose every auxiliary parameter in the wrapped forward's output graph.

    Missing evidence may skip an injected span, while an auxiliary loss still
    uses its projector. With find_unused_parameters=True, DDP would otherwise
    pre-mark the projector unused and then receive its backward hook a second
    time. A zero-valued dependency gives skipped parameters zero gradients and
    keeps them visible even when evidence availability differs between ranks.
    Call after input preparation so conditional span injection cannot remove
    this dependency.
    """
    if not torch.is_grad_enabled():
        return inputs_embeds
    anchor = inputs_embeds.new_zeros(())
    seen = set()
    for module in modules:
        if module is None:
            continue
        for parameter in module.parameters():
            if parameter.requires_grad and parameter.numel() and id(parameter) not in seen:
                seen.add(id(parameter))
                anchor = anchor + parameter.reshape(-1)[0].to(
                    device=inputs_embeds.device, dtype=inputs_embeds.dtype
                ) * 0
    return inputs_embeds + anchor
