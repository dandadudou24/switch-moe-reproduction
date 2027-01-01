"""Synthetic next-token data shared by the Dense and Switch experiments."""

import torch
from torch.utils.data import DataLoader, TensorDataset

CONTENT_SIZE = 32
VOCAB_SIZE = CONTENT_SIZE + 4
SEQ_LEN = 32
IGNORE_INDEX = -100


def generate_dataset(
    size: int, *, seed: int, noise_prob: float = 0.05
) -> TensorDataset:
    """Build [rule, x0, ..., x31] samples using a private CPU generator.

    Noise replaces a transition result, so the next step sees the noisy value.
    Only the unpredictable x0 target is masked. The rule stays in the input.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= noise_prob <= 1:
        raise ValueError("noise_prob must be in [0, 1]")

    rng = torch.Generator().manual_seed(seed)
    x = torch.arange(CONTENT_SIZE)
    transitions = torch.stack(
        [(x + 1) % CONTENT_SIZE, (3 * x + 1) % CONTENT_SIZE,
         x ^ 7, (x + 5) % CONTENT_SIZE]
    )
    rules = torch.randint(len(transitions), (size,), generator=rng)
    sequence = torch.empty((size, SEQ_LEN + 1), dtype=torch.long)
    sequence[:, 0] = CONTENT_SIZE + rules
    sequence[:, 1] = torch.randint(CONTENT_SIZE, (size,), generator=rng)
    for pos in range(2, SEQ_LEN + 1):
        following = transitions[rules, sequence[:, pos - 1]]
        if noise_prob:
            replace = torch.rand(size, generator=rng) < noise_prob
            random_tokens = torch.randint(CONTENT_SIZE, (size,), generator=rng)
            following = torch.where(replace, random_tokens, following)
        sequence[:, pos] = following

    inputs = sequence[:, :-1].contiguous()
    targets = sequence[:, 1:].clone()
    targets[:, 0] = IGNORE_INDEX
    return TensorDataset(inputs, targets)


def build_dataloaders(
    *, batch_size: int = 32, seed: int = 42, data_seed: int = 1001,
    noise_prob: float = 0.05,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return train, validation and test loaders. Only training order uses seed."""
    train, val, test = (
        generate_dataset(size, seed=data_seed + i, noise_prob=noise_prob)
        for i, size in enumerate((4096, 512, 512))
    )
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True,
                   generator=torch.Generator().manual_seed(seed)),
        DataLoader(val, batch_size=batch_size, shuffle=False),
        DataLoader(test, batch_size=batch_size, shuffle=False),
    )
