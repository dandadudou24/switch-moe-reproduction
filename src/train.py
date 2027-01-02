"""Train from the repository root with python -m src.train --help."""

import argparse
import copy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import IGNORE_INDEX, SEQ_LEN, build_dataloaders
from .eval_metrics import SplitMetrics, normalize_config, summarize_split, write_run
from .model import CausalTransformer


def run_split(model, loader, device, experts, *, optimizer=None, alpha=0.0):
    training = optimizer is not None
    model.train(training)
    meter = SplitMetrics(num_experts=experts)
    aux_sum = token_count = 0
    with torch.set_grad_enabled(training):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, aux, stats = model(inputs)
            if training:
                ce = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=IGNORE_INDEX)
                loss = ce + alpha * aux
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                optimizer.step()
                aux_sum += float(aux.detach()) * inputs.numel()
                token_count += inputs.numel()
            meter.update_logits(logits.detach(), targets, stats=stats)
    record = meter.snapshot()
    if training:
        record["aux_loss"] = aux_sum / token_count
        record["total_loss"] = record["nll_sum"] / record["target_tokens"] + alpha * record["aux_loss"]
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["dense", "moe"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--aux-coef", type=float, default=0.01)
    parser.add_argument("--capacity-factor", type=float, default=1.25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-test", action="store_true",
                        help="Write smoke.json without evaluating the test split")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    output = args.output_dir / ("smoke.json" if args.skip_test else "metrics.json")
    if output.exists():
        parser.error(f"{output} already exists, use a fresh directory")
    config = normalize_config(vars(args))
    experts = config["num_experts"]
    torch.manual_seed(args.seed)
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    data = dict(data_seed=1001, noise_prob=0.05, batch_size=args.batch_size)
    train, val, test = build_dataloaders(seed=args.seed, **data)
    dims = dict(d_model=64, d_ff=128, n_heads=4)
    model = CausalTransformer(args.model, **dims, num_experts=args.num_experts,
                              capacity_factor=args.capacity_factor).to(args.device)
    lr = 3e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    metadata = dict(**data, **dims, dataset_sizes=[len(d.dataset) for d in (train, val, test)],
                    seq_len=SEQ_LEN, eval_batch_size=args.batch_size, n_layers=1, lr=lr,
                    device=args.device, torch_version=torch.__version__, optimizer="AdamW")
    history = []
    best_ce = float("inf")
    for epoch in range(1, args.epochs + 1):
        training = run_split(model, train, args.device, experts, optimizer=optimizer,
                             alpha=config["aux_coef"] or 0.0)
        validation = run_split(model, val, args.device, experts)
        history.append(dict(epoch=epoch, train=training, val=validation))
        scores = summarize_split(validation, experts)
        if scores["ce"] < best_ce:
            best_ce, best_epoch = scores["ce"], epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f"epoch={epoch} train_loss={training['total_loss']:.5f} "
              f"val_ce={scores['ce']:.5f} ppl={scores['ppl']:.4f} "
              f"accuracy={scores['accuracy']:.2%}", flush=True)

    run = dict(config=config, num_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
               epochs=history, best_epoch=best_epoch, metadata=metadata)
    if args.skip_test:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(run, stream, indent=2, allow_nan=False)
    else:
        model.load_state_dict(best_state)
        final = run_split(model, test, args.device, experts)
        write_run(args.output_dir, **run, test=final)
        print("test:", summarize_split(final, experts))
    print(output)


if __name__ == "__main__":
    main()
