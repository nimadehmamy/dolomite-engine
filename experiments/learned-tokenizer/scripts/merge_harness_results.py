#!/usr/bin/env python3
"""Merge newly evaluated lm-eval task results (e.g. gsm8k, gsm8k_cot) into an existing
canonical `harness_results*.json` inside an unsharded checkpoint directory.

Atomically updates the canonical `harness_results*.json` in place so `compute_avg11.py`,
`log_eval_to_wandb.py`, and `collect_results_for_git.sh` see one unified 15-task JSON.

Usage:
  python merge_harness_results.py <unsharded_dir> <topup_json_or_dir>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

MERGE_DICT_KEYS = ("results", "groups", "group_subtasks", "configs", "versions", "n-shot", "higher_is_better", "n-samples")


def find_latest_json(path: Path, pattern: str = "*.json") -> Path | None:
    if path.is_file():
        return path
    cands = sorted(path.glob(pattern))
    return cands[-1] if cands else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge lm-eval top-up JSON into canonical harness_results*.json")
    parser.add_argument("unsharded_dir", type=Path)
    parser.add_argument("topup_path", type=Path)
    args = parser.parse_args()

    topup_file = find_latest_json(args.topup_path, "*.json")
    if topup_file is None or not topup_file.exists():
        print(f"FATAL: no top-up JSON found at {args.topup_path}", file=sys.stderr)
        sys.exit(1)

    base_file = find_latest_json(args.unsharded_dir, "harness_results*.json")
    topup_data = json.loads(topup_file.read_text())

    if base_file is None:
        dest = args.unsharded_dir / "harness_results.json"
        dest.write_text(json.dumps(topup_data, indent=2))
        print(f"[merge_harness_results] No base harness_results*.json found; wrote {dest}")
        return

    base_data = json.loads(base_file.read_text())
    merged_tasks = sorted((topup_data.get("results") or {}).keys())

    for key in MERGE_DICT_KEYS:
        if isinstance(topup_data.get(key), dict):
            if not isinstance(base_data.get(key), dict):
                base_data[key] = {}
            base_data[key].update(topup_data[key])

    tmp_file = base_file.with_suffix(".json.tmp")
    tmp_file.write_text(json.dumps(base_data, indent=2))
    os.replace(tmp_file, base_file)
    print(f"[merge_harness_results] Merged {merged_tasks} from {topup_file.name} -> {base_file}")


if __name__ == "__main__":
    main()
