import math

import pytest

from src.eval_metrics import SplitMetrics, summarize_split, validate_run


def quality(nll=4.0, correct=2, tokens=4, routing=None):
    record = {"nll_sum": nll, "correct": correct, "target_tokens": tokens}
    if routing is not None:
        record["routing"] = routing
    return record


def route(pre=(3, 1), accepted=(2, 1), dropped=1, total=4):
    return {"pre_counts": list(pre), "accepted_counts": list(accepted),
            "dropped_count": dropped, "total_tokens": total}


def test_split_metrics_use_token_weighted_sums_and_report_routing():
    metrics = SplitMetrics(num_experts=2)
    metrics.update(nll_sum=2.0, correct=1, target_tokens=2,
                   stats=route(pre=(2, 2), accepted=(2, 1), dropped=1, total=4))
    metrics.update(nll_sum=9.0, correct=2, target_tokens=3,
                   stats=route(pre=(3, 1), accepted=(2, 1), dropped=1, total=4))

    result = summarize_split(metrics.snapshot(), num_experts=2)
    assert result["ce"] == pytest.approx(11 / 5)
    assert result["accuracy"] == pytest.approx(3 / 5)
    assert result["route_cv"] == pytest.approx(0.25)
    assert result["overflow_rate"] == pytest.approx(2 / 8)
    assert result["avg_ffn_paths"] == pytest.approx(6 / 8)
    assert result["routing"]["pre_counts"] == [5, 3]


def test_dense_metrics_do_not_require_routing():
    result = summarize_split(quality(nll=2.0, correct=1, tokens=2), num_experts=None)
    assert result["ce"] == pytest.approx(1.0)
    assert result["ppl"] == pytest.approx(math.e)
    assert result["avg_ffn_paths"] == 1.0
    assert result["route_cv"] is None


def test_rejects_nonconserving_route_counts():
    with pytest.raises(ValueError, match="conserve"):
        summarize_split(
            quality(
                routing=route(
                    pre=(3, 0),
                    accepted=(2, 0),
                    dropped=1,
                    total=4,
                )
            ),
            2,
        )


def test_logits_metrics_ignore_first_target_and_include_all_input_tokens_in_route_counts():
    torch = pytest.importorskip("torch")
    metrics = SplitMetrics(num_experts=2)
    logits = torch.tensor([[[8.0, 0, 0], [0, 8.0, 0], [8.0, 0, 0]]])
    targets = torch.tensor([[2, 1, 0]])
    stats = route(pre=(2, 1), accepted=(2, 1), dropped=0, total=3)
    metrics.update_logits(logits, targets, stats)

    snapshot = metrics.snapshot()
    assert snapshot["target_tokens"] == 2
    assert snapshot["correct"] == 2
    assert snapshot["routing"]["total_tokens"] == 3
    assert snapshot["routing"]["pre_counts"] == [2, 1]


def test_validate_moe_run_requires_route_metrics_for_val_and_test():
    routing = route()
    record = {
        "schema_version": 1,
        "config": {"model": "moe", "seed": 42, "num_experts": 2,
                    "aux_coef": 0.01, "capacity_factor": 1.25},
        "num_params": 1000,
        "epochs": [{"epoch": 1, "train": quality(),
                     "val": quality(routing=routing)}],
        "best_epoch": 1,
        "test": quality(routing=routing),
        "metadata": {},
    }
    validated = validate_run(record)
    assert validated["best_epoch"] == 1
    assert validated["test"]["overflow_rate"] == pytest.approx(0.25)

    record["test"] = quality()
    with pytest.raises(ValueError, match="routing statistics"):
        validate_run(record)
