from dataclasses import asdict

import pytest
import torch

from keith_llm.config import load_config
from keith_llm.model import Transformer
from keith_llm.train.offload import offload_moments


@pytest.mark.parametrize("stage", ["fresh", "continued"])
def test_capacity_controls(stage):
    _, baseline = load_config(f"configs/{stage}-125m.yaml")
    preset, _ = load_config("configs/350m.yaml")
    model, training = load_config(f"configs/{stage}-350m.yaml")
    assert model == preset
    with torch.device("meta"):
        assert Transformer(model).num_params() == 352363520
    assert asdict(training) == dict(
        asdict(baseline), out_dir=f"checkpoints/{stage}-350m", offload_optimizer=True
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_offload_matches_fused_adam():
    def run(enabled):
        p = torch.nn.Parameter(torch.arange(64, device="cuda", dtype=torch.float32))
        optimizer = torch.optim.AdamW([p], fused=True)
        if enabled:
            offload_moments(optimizer, "cuda")
        for _ in range(3):
            p.square().sum().backward()
            optimizer.step()
            optimizer.zero_grad()
            state = optimizer.state[p]
            assert state["step"].is_cuda
            assert state["exp_avg"].is_cuda != enabled
            assert state["exp_avg_sq"].is_cuda != enabled
        return p.detach().cpu()

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)
