"""Checks for the shared synthetic data and evaluation contract."""

import pytest
import torch

from src.data import build_dataloaders, generate_dataset
from src.eval_metrics import SplitMetrics


def test_clean_sequences_follow_all_four_rules():
    inputs, targets = generate_dataset(256, seed=7, noise_prob=0).tensors
    assert inputs.shape == targets.shape == (256, 32)
    assert inputs.dtype == targets.dtype == torch.long
    assert set(inputs[:, 0].tolist()) == {32, 33, 34, 35}
    assert torch.all((0 <= inputs[:, 1:]) & (inputs[:, 1:] < 32))
    assert torch.all(targets[:, 0] == -100)
    assert torch.equal(inputs[:, 2:], targets[:, 1:-1])

    for marker in range(32, 36):
        rows = inputs[:, 0] == marker
        x = inputs[rows, 1:]
        expected = ((x + 1) % 32, (3 * x + 1) % 32, x ^ 7, (x + 5) % 32)
        assert torch.equal(targets[rows, 1:], expected[marker - 32])


def test_noise_is_reproducible_and_does_not_change_global_rng():
    before = torch.random.get_rng_state()
    clean = generate_dataset(128, seed=9, noise_prob=0).tensors
    noisy = generate_dataset(128, seed=9).tensors
    repeat = generate_dataset(128, seed=9).tensors
    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.equal(clean[0][:, :2], noisy[0][:, :2])
    assert not torch.equal(clean[1], noisy[1])
    assert torch.all((0 <= noisy[1][:, 1:]) & (noisy[1][:, 1:] < 32))
    for a, b in zip(noisy, repeat):
        assert torch.equal(a, b)


@pytest.mark.parametrize("prob", [-0.01, 1.01])
def test_invalid_noise(prob):
    with pytest.raises(ValueError, match="noise_prob"):
        generate_dataset(10, seed=1, noise_prob=prob)


def test_training_seed_changes_shuffle_only():
    loaders = build_dataloaders(seed=42)
    other = build_dataloaders(seed=43)
    assert [len(loader.dataset) for loader in loaders] == [4096, 512, 512]
    train, val, test = loaders
    assert not torch.equal(val.dataset.tensors[0], test.dataset.tensors[0])
    for a, b in zip(loaders, other):
        for x, y in zip(a.dataset.tensors, b.dataset.tensors):
            assert torch.equal(x, y)
    assert not torch.equal(next(iter(train))[0], next(iter(other[0]))[0])
    for loader in (val, test):
        assert torch.equal(torch.cat([x for x, _ in loader]), loader.dataset.tensors[0])


def test_metrics_count_all_inputs_but_skip_random_targets():
    train, _, _ = build_dataloaders()
    inputs, targets = next(iter(train))
    assert inputs.numel() == 1024
    meter = SplitMetrics(num_experts=4)
    stats = dict(pre_counts=[256] * 4, accepted_counts=[256] * 4,
                 dropped_count=0, total_tokens=inputs.numel())
    meter.update_logits(torch.zeros(32, 32, 36), targets, stats=stats)
    record = meter.snapshot()
    assert record["target_tokens"] == 992
    assert record["routing"]["total_tokens"] == 1024
