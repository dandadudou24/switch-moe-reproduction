"""Evaluation counters and metrics.json contract for the Switch MoE experiment.

This module imports PyTorch only when update_logits() is called. It does not
implement routing, training, or checkpointing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import pstdev

# ID -> (directory prefix, --model, --num-experts, --aux-coef, --capacity-factor)
EXPERIMENTS = {
    "A": ("dense", "dense", None, None, None),
    "B": ("moe-no-aux", "moe", 4, 0.0, 1.25),
    "C": ("moe-aux", "moe", 4, 0.01, 1.25),
    "D1": ("moe-cap1", "moe", 4, 0.01, 1.0),
    "D2": ("moe-cap2", "moe", 4, 0.01, 2.0),
    "E2": ("moe-e2", "moe", 2, 0.01, 1.25),
    "E8": ("moe-e8", "moe", 8, 0.01, 1.25),
}


def _object(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(value)


def normalize_config(config):
    config = _object(config, "config")
    model = config.get("model")
    seed = _integer(config.get("seed"), "config.seed")
    if model == "dense":
        return dict(model=model, seed=seed, num_experts=None, aux_coef=None, capacity_factor=None)
    if model != "moe":
        raise ValueError("config.model must be 'dense' or 'moe'")
    experts = _integer(config.get("num_experts"), "config.num_experts", 1)
    alpha = _number(config.get("aux_coef"), "config.aux_coef")
    capacity = _number(config.get("capacity_factor"), "config.capacity_factor")
    if capacity <= 0:
        raise ValueError("config.capacity_factor must be > 0")
    return dict(model=model, seed=seed, num_experts=experts, aux_coef=alpha, capacity_factor=capacity)


def experiment_id(config):
    settings = tuple(config[key] for key in ("model", "num_experts", "aux_coef", "capacity_factor"))
    for label, (_, *planned) in EXPERIMENTS.items():
        if settings == tuple(planned):
            return label
    _, experts, alpha, capacity = settings
    return f"MoE E={experts}, a={alpha}, c={capacity}"


def _checked_quality(raw):
    nll_sum = _number(raw.get("nll_sum"), "nll_sum")
    correct = _integer(raw.get("correct"), "correct")
    tokens = _integer(raw.get("target_tokens"), "target_tokens", 1)
    if correct > tokens:
        raise ValueError("correct cannot exceed target_tokens")
    return nll_sum, correct, tokens


def _counter_array(value, experts, name):
    if not isinstance(value, (list, tuple)) or len(value) != experts:
        raise ValueError(f"{name} must contain {experts} expert counts")
    return [_integer(count, f"{name}[{i}]") for i, count in enumerate(value)]


def _checked_route(raw, experts):
    raw = _object(raw, "routing")
    pre = _counter_array(raw.get("pre_counts"), experts, "pre_counts")
    accepted = _counter_array(raw.get("accepted_counts"), experts, "accepted_counts")
    dropped = _integer(raw.get("dropped_count"), "dropped_count")
    total = _integer(raw.get("total_tokens"), "total_tokens", 1)
    if any(a > p for a, p in zip(accepted, pre)):
        raise ValueError("accepted_counts cannot exceed pre_counts for any expert")
    if sum(pre) != total or sum(accepted) + dropped != total:
        raise ValueError("routing counts must conserve total_tokens")
    return dict(pre_counts=pre, accepted_counts=accepted, dropped_count=dropped, total_tokens=total)


def summarize_split(raw, num_experts, *, routing_required=True):
    """Derive metrics from one whole split's summed counts, never batch means."""
    raw = _object(raw, "split")
    nll_sum, correct, tokens = _checked_quality(raw)
    ce = nll_sum / tokens
    try:
        ppl = math.exp(ce)
    except OverflowError as error:
        raise ValueError("PPL overflows; check the CE numerator and denominator") from error
    result = dict(ce=ce, ppl=ppl, accuracy=correct / tokens, target_tokens=tokens,
                  routing=None, route_cv=None, overflow_rate=None,
                  avg_ffn_paths=1.0 if num_experts is None else None)
    route = raw.get("routing")
    if num_experts is None:
        if route is not None:
            raise ValueError("Dense results must not contain routing statistics")
    elif route is None:
        if routing_required:
            raise ValueError("MoE requires routing statistics for this split")
    else:
        counts = _checked_route(route, num_experts)
        total = counts["total_tokens"]
        if tokens > total:
            raise ValueError("target_tokens cannot exceed routed total_tokens")
        before = [count / total for count in counts["pre_counts"]]
        after = [count / total for count in counts["accepted_counts"]]
        overflow = counts["dropped_count"] / total
        result.update(routing={**counts, "pre_fractions": before, "accepted_fractions": after},
                      route_cv=pstdev(before) * num_experts, overflow_rate=overflow,
                      avg_ffn_paths=sum(counts["accepted_counts"]) / total)
    return result


def _to_python(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


class SplitMetrics:
    """One accumulator per epoch/split. For MoE pass its number of experts."""

    def __init__(self, num_experts=None):
        if num_experts is not None:
            _integer(num_experts, "num_experts", 1)
        self.num_experts = num_experts
        self.nll_sum = 0.0
        self.correct = 0
        self.target_tokens = 0
        self.routing = None if num_experts is None else dict(
            pre_counts=[0] * num_experts, accepted_counts=[0] * num_experts,
            dropped_count=0, total_tokens=0,
        )

    def update(self, *, nll_sum, correct, target_tokens, stats=None):
        """Add precomputed batch sums; stats uses the SwitchMoE README keys."""
        nll, hits, tokens = _checked_quality(dict(
            nll_sum=_to_python(nll_sum), correct=_to_python(correct), target_tokens=_to_python(target_tokens),
        ))
        if self.routing is None:
            if stats:
                raise ValueError("Nonempty routing stats supplied to a quality-only accumulator")
        else:
            raw = _object(stats, "batch stats")
            route = _checked_route({key: _to_python(raw.get(key)) for key in self.routing}, self.num_experts)
            if route["total_tokens"] < tokens:
                raise ValueError("target_tokens cannot exceed routed total_tokens")
            for key in ("pre_counts", "accepted_counts"):
                self.routing[key] = [a + b for a, b in zip(self.routing[key], route[key])]
            for key in ("dropped_count", "total_tokens"):
                self.routing[key] += route[key]
        self.nll_sum += nll
        self.correct += hits
        self.target_tokens += tokens

    def update_logits(self, logits, targets, stats=None):
        """Score aligned [B,L,V] logits / [B,L] targets, ignoring target column 0.

        Targets must already be next-token targets, with the original columns
        still present. The routing stats still include all model input tokens.
        """
        import torch
        import torch.nn.functional as F

        if logits.ndim != 3 or targets.ndim != 2 or logits.shape[:2] != targets.shape:
            raise ValueError("expected logits [B,L,V] and aligned targets [B,L]")
        if logits.shape[1] < 2:
            raise ValueError("need at least two positions to omit the first target")
        if self.routing is not None and stats is not None:
            raw = _object(stats, "batch stats")
            if _to_python(raw.get("total_tokens")) != targets.numel():
                raise ValueError("routing total_tokens must include all B*L positions")
        with torch.no_grad():
            scores = logits[:, 1:, :].float()
            gold = targets[:, 1:]
            valid = gold.ne(-100)
            nll = F.cross_entropy(scores.reshape(-1, scores.size(-1)), gold.reshape(-1),
                                  ignore_index=-100, reduction="sum")
            hits = ((scores.argmax(dim=-1) == gold) & valid).sum()
            self.update(nll_sum=nll, correct=hits, target_tokens=valid.sum(), stats=stats)

    def snapshot(self):
        """Return independent Python counts suitable for JSON serialization."""
        if self.target_tokens == 0:
            raise ValueError("cannot report an empty split")
        result = dict(nll_sum=self.nll_sum, correct=self.correct, target_tokens=self.target_tokens)
        if self.routing is not None:
            result["routing"] = {
                key: list(value) if isinstance(value, list) else value for key, value in self.routing.items()
            }
        return result


def validate_run(raw):
    """Validate one finished run and return the derived metrics used to report it."""
    raw = _object(raw, "run")
    if type(raw.get("schema_version")) is not int or raw["schema_version"] != 1:
        raise ValueError("expected schema_version=1")
    config = normalize_config(raw.get("config"))
    experts = config["num_experts"]
    num_params = _integer(raw.get("num_params"), "num_params", 1)
    logged_epochs = raw.get("epochs")
    if not isinstance(logged_epochs, list) or not logged_epochs:
        raise ValueError("epochs must be a nonempty list")
    history = []
    for number, entry in enumerate(logged_epochs, start=1):
        try:
            entry = _object(entry, "epoch record")
            if _integer(entry.get("epoch"), "epoch", 1) != number:
                raise ValueError("epochs must be ordered and contiguous starting at 1")
            history.append(dict(epoch=number,
                                train=summarize_split(entry.get("train"), experts, routing_required=False),
                                val=summarize_split(entry.get("val"), experts)))
        except ValueError as error:
            raise ValueError(f"epoch {number}: {error}") from error
    best = min(history, key=lambda entry: (entry["val"]["ce"], entry["epoch"]))["epoch"]
    if _integer(raw.get("best_epoch"), "best_epoch", 1) != best:
        raise ValueError(f"best_epoch must be {best} (minimum unrounded val CE; earliest on ties)")
    try:
        test = summarize_split(raw.get("test"), experts)
    except ValueError as error:
        raise ValueError(f"test: {error}") from error
    metadata = _object(raw.get("metadata", {}), "metadata")
    return dict(config=config, num_params=num_params, epochs=history, best_epoch=best,
                test=test, metadata=metadata)


def write_run(output_dir, *, config, num_params, epochs, best_epoch, test, metadata=None):
    """Write <output_dir>/metrics.json after testing the selected checkpoint."""
    record = dict(schema_version=1, config=normalize_config(config), num_params=num_params,
                  epochs=epochs, best_epoch=best_epoch, test=test,
                  metadata={} if metadata is None else metadata)
    validate_run(record)
    payload = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "metrics.json"
    if path.exists():
        raise FileExistsError(f"Already exists: {path}. Use a fresh output directory.")
    temporary = directory / ".metrics.json.tmp"
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)
    return path
