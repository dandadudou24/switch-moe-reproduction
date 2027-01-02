"""Model, optimizer and reporting integration checks on small batches."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from src import train
from src.data import generate_dataset
from src.eval_metrics import validate_run
from src.model import CausalTransformer


def test_dense_is_causal_and_updates_parameters():
    model = CausalTransformer().eval()
    x, y = generate_dataset(4, seed=11).tensors
    changed = x.clone()
    changed[:, 16:] = (changed[:, 16:] + 1) % 32
    logits, aux, stats = model(x)
    assert logits.shape == (4, 32, 36)
    assert aux.ndim == 0 and aux.item() == 0 and stats == {}
    torch.testing.assert_close(logits[:, :16], model(changed)[0][:, :16])
    before = model.ffn[0].weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    record = train.run_split(model, [(x, y)], "cpu", None, optimizer=optimizer)
    assert record["target_tokens"] == 124
    assert torch.isfinite(model.ffn[0].weight.grad).all()
    assert not torch.equal(before, model.ffn[0].weight)


def test_switch_contract_with_zero_branch(monkeypatch):
    # Contract double only. No router or expert implementation is simulated.
    class ZeroBranch(nn.Module):
        def __init__(self, d_model, d_ff, num_experts, capacity_factor):
            super().__init__()
            assert (d_model, d_ff, num_experts, capacity_factor) == (64, 128, 2, 1.25)
            self.aux = nn.Parameter(torch.tensor(2.0))

        def forward(self, x):
            n = x.size(0) * x.size(1)
            stats = dict(pre_counts=[n, 0], accepted_counts=[n, 0],
                         dropped_count=0, total_tokens=n)
            return torch.zeros_like(x), self.aux, stats

    monkeypatch.setitem(sys.modules, "src.moe", SimpleNamespace(SwitchMoE=ZeroBranch))
    model = CausalTransformer("moe", num_experts=2)
    x, y = generate_dataset(2, seed=5).tensors
    residual = []
    hook = model.ffn_norm.register_forward_pre_hook(lambda _, args: residual.append(args[0]))
    logits, aux, _ = model(x)
    hook.remove()
    torch.testing.assert_close(logits, model.head(residual[0]))
    assert aux.item() == 2
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    result = train.run_split(model, [(x, y)], "cpu", 2, optimizer=optimizer, alpha=0.01)
    assert model.ffn.aux.grad.item() == pytest.approx(0.01)
    assert result["routing"]["total_tokens"] == 64
    assert result["total_loss"] == pytest.approx(result["nll_sum"] / 62 + 0.02)


def test_cli_restores_earliest_best_and_exports_once(tmp_path, monkeypatch):
    loaders = [DataLoader(generate_dataset(5, seed=i), batch_size=3) for i in range(3)]
    monkeypatch.setattr(train, "build_dataloaders", lambda **kwargs: loaders)
    original = train.run_split
    weights = []

    def record_split(model, loader, *args, **kwargs):
        record = original(model, loader, *args, **kwargs)
        if loader is loaders[1]:
            weights.append(model.token.weight.detach().clone())
            record["nll_sum"] = 155.0  # Force a validation tie.
        if loader is loaders[2]:
            assert not torch.equal(weights[0], weights[1])
            torch.testing.assert_close(model.token.weight, weights[0])
        return record

    monkeypatch.setattr(train, "run_split", record_split)
    args = ["--model", "dense", "--device", "cpu", "--epochs", "2",
            "--output-dir", str(tmp_path)]
    train.main(args)
    path = tmp_path / "metrics.json"
    run = validate_run(json.loads(path.read_text(encoding="utf-8")))
    assert run["best_epoch"] == 1 and run["test"]["target_tokens"] == 155
    with pytest.raises(SystemExit):
        train.main(args)


def test_smoke_skips_test_split(tmp_path, monkeypatch):
    loader = DataLoader(generate_dataset(2, seed=3), batch_size=2)
    monkeypatch.setattr(train, "build_dataloaders",
                        lambda **kwargs: (loader, loader, SimpleNamespace(dataset=[])))
    train.main(["--model", "dense", "--epochs", "1", "--skip-test",
                "--device", "cpu", "--output-dir", str(tmp_path)])
    assert (tmp_path / "smoke.json").exists()
    assert not (tmp_path / "metrics.json").exists()
