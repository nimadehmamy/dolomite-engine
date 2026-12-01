#!/usr/bin/env python3
"""Log unsharded eval results (Avg11, per-task scores, MMLU, GSM8K, WT-PPL, shared BPB)
directly to the SAME W&B training run's summary (`eval/*` keys).

Resolves the exact W&B run ID in order:
  1. `<save_path>/global_step<step>/experiments_tracker.json` (exact run id/entity/project saved by lm_engine)
  2. Fallback via `wandb.Api()` lookup by `display_name == <arm_name>` (picking non-crashed run with max step)

Safe & idempotent: updates `run.summary` via W&B API without altering training step history.

Usage:
  python log_eval_to_wandb.py <unsharded_or_results_dir> [--save-path <dir>] [--step <N>] [--arm <name>] [--project learned-tokenizer-400m-32B] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

AVG11_TASKS = [
    ("arc_challenge", "acc_norm"),
    ("arc_easy", "acc_norm"),
    ("boolq", "acc"),
    ("copa", "acc"),
    ("hellaswag", "acc_norm"),
    ("openbookqa", "acc_norm"),
    ("piqa", "acc_norm"),
    ("race", "acc"),
    ("sciq", "acc_norm"),
    ("winogrande", "acc"),
    ("lambada_openai", "acc"),
]


def extract_eval_metrics(results_dir: Path, step: int | None = None) -> dict[str, float | int]:
    metrics: dict[str, float | int] = {}
    if step is not None:
        metrics["eval/step"] = int(step)

    bpb_file = results_dir / "shared_bpb.json"
    if bpb_file.exists():
        d = json.loads(bpb_file.read_text())
        if "overall_bpb" in d:
            metrics["eval/shared_bpb"] = float(d["overall_bpb"])
        if "bytes_per_token" in d:
            metrics["eval/shared_bpt"] = float(d["bytes_per_token"])
        if "throughput_kb_per_sec" in d:
            metrics["eval/shared_eval_kb_per_sec"] = float(d["throughput_kb_per_sec"])
        for dom, info in (d.get("per_domain") or {}).items():
            if isinstance(info, dict) and "bpb" in info:
                metrics[f"eval/shared_bpb_{dom}"] = float(info["bpb"])

    h_files = sorted(results_dir.glob("harness_results*.json"))
    if h_files:
        raw = json.loads(h_files[-1].read_text())
        res = raw.get("results", {})
        task_vals = []
        for task, metric_key in AVG11_TASKS:
            t_dict = res.get(task, {})
            val = t_dict.get(f"{metric_key},none", t_dict.get(metric_key))
            if val is not None:
                v_pct = float(val) * 100.0
                metrics[f"eval/{task}"] = v_pct
                task_vals.append(v_pct)
        if len(task_vals) == len(AVG11_TASKS):
            metrics["eval/avg11"] = sum(task_vals) / len(task_vals)

        mmlu = res.get("mmlu", {}).get("acc,none")
        if mmlu is not None:
            metrics["eval/mmlu"] = float(mmlu) * 100.0

        gsm_strict = res.get("gsm8k", {}).get("exact_match,strict-match")
        if gsm_strict is not None:
            metrics["eval/gsm8k_strict"] = float(gsm_strict) * 100.0
        gsm_flex = res.get("gsm8k", {}).get("exact_match,flexible-extract")
        if gsm_flex is not None:
            metrics["eval/gsm8k_flex"] = float(gsm_flex) * 100.0
        gsm_cot = res.get("gsm8k_cot", {}).get("exact_match,flexible-extract")
        if gsm_cot is not None:
            metrics["eval/gsm8k_cot"] = float(gsm_cot) * 100.0

        wt_ppl = res.get("wikitext", {}).get("word_perplexity,none")
        if wt_ppl is not None:
            metrics["eval/wikitext_ppl"] = float(wt_ppl)
        wt_bpb = res.get("wikitext", {}).get("bits_per_byte,none")
        if wt_bpb is not None:
            metrics["eval/wikitext_bpb"] = float(wt_bpb)

    return metrics


def resolve_wandb_target(
    save_path: Path | None,
    step: int | None,
    arm_name: str,
    default_project: str,
    default_entity: str | None,
) -> tuple[str, str, str]:
    import wandb

    # 1. Exact experiments_tracker.json saved inside global_step<N>
    if save_path is not None:
        candidates = []
        if step is not None:
            candidates.append(save_path / f"global_step{step}" / "experiments_tracker.json")
        candidates.extend(sorted(save_path.glob("global_step*/experiments_tracker.json"), reverse=True))
        for cand in candidates:
            if cand.exists():
                info = json.loads(cand.read_text())
                if info.get("id") and info.get("project"):
                    entity = info.get("entity") or default_entity or wandb.Api().default_entity
                    return entity, info["project"], info["id"]

    # 2. Fallback: look up matching run by display_name on W&B API (prefer finished/running with highest iteration)
    api = wandb.Api()
    entity = default_entity or api.default_entity
    runs = list(api.runs(f"{entity}/{default_project}", filters={"display_name": arm_name}))
    if not runs:
        raise RuntimeError(f"No W&B run named '{arm_name}' found in {entity}/{default_project}")

    def rank_key(r):
        state_pri = {"finished": 3, "running": 2}.get(r.state, 0)
        it = int((r.summary or {}).get("iteration", (r.summary or {}).get("_step", 0)) or 0)
        return (state_pri, it)

    best = max(runs, key=rank_key)
    return entity, default_project, best.id


def main() -> None:
    parser = argparse.ArgumentParser(description="Log eval metrics to the matching W&B training run.")
    parser.add_argument("results_dir", type=Path, help="Dir containing shared_bpb.json and/or harness_results*.json")
    parser.add_argument("--save-path", type=Path, default=None, help="Checkpoint save_path containing global_step<N>")
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--arm", type=str, default=None)
    parser.add_argument("--project", default="learned-tokenizer-400m-32B")
    parser.add_argument("--entity", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    results_dir = args.results_dir.resolve()
    arm_name = args.arm or (args.save_path.name if args.save_path else results_dir.parent.name)
    step = args.step
    if step is None:
        name = results_dir.name
        for prefix in ("unsharded_step", "step"):
            if name.startswith(prefix) and name[len(prefix) :].isdigit():
                step = int(name[len(prefix) :])
                break

    metrics = extract_eval_metrics(results_dir, step=step)
    if not metrics or (len(metrics) == 1 and "eval/step" in metrics):
        print(f"[log_eval_to_wandb] No eval JSON metrics found in {results_dir}; skipping.")
        return

    entity, project, run_id = resolve_wandb_target(args.save_path, step, arm_name, args.project, args.entity)
    print(f"[log_eval_to_wandb] Target W&B run: {entity}/{project}/{run_id} (arm={arm_name}, {len(metrics)} keys)")
    for k in ("eval/avg11", "eval/shared_bpb", "eval/shared_bpb_web", "eval/shared_bpb_math", "eval/wikitext_ppl", "eval/mmlu", "eval/gsm8k_cot"):
        if k in metrics:
            print(f"  {k:24s} = {metrics[k]:.4f}")

    if args.dry_run:
        print("[log_eval_to_wandb] --dry-run set; not uploading.")
        return

    import wandb

    run = wandb.Api().run(f"{entity}/{project}/{run_id}")
    for k, v in metrics.items():
        run.summary[k] = v
    run.update()
    print(f"[log_eval_to_wandb] Updated W&B summary on {run.url}")


if __name__ == "__main__":
    main()
