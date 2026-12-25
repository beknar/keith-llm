"""Stage Adam moments in host memory between GPU updates."""

import torch


def move_moments(optimizer, device):
    for state in optimizer.state.values():
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if name in state:
                state[name] = state[name].to(device)


def offload_moments(optimizer, device):
    """Keep the fused step and its scalar counters on the training device."""
    if torch.device(device).type != "cuda":
        return
    move_moments(optimizer, "cpu")
    optimizer.register_step_pre_hook(lambda opt, args, kwargs: move_moments(opt, device))
    optimizer.register_step_post_hook(lambda opt, args, kwargs: move_moments(opt, "cpu"))
