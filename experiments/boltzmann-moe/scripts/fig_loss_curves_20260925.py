#!/usr/bin/env python3
"""
Loss curves and token efficiency analysis for FineWeb-Edu scaling experiments.

Extracts training loss from bsub stderr logs, produces:
  1. Three-panel loss curve figure (d=768, d=1024, d=1280)
  2. Token efficiency heatmap at d=1024
  3. JSON data file for reproducibility

Usage (CPU only -- no GPU needed):
  source /proj/dmfexp/nima/Code/nanoGPT-og/.venv/bin/activate
  export PYTHONPATH=/proj/dmfexp/nima/Code/dolomite-engine:${PYTHONPATH:-}
  python experiments/boltzmann-moe/scripts/fig_loss_curves_20260925.py
"""

import json
import os
import re
from pathlib import Path
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.ndimage import gaussian_filter1d

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

BSUB_DIR = Path(os.path.expanduser("~/bsub_logs"))
SCRIPT_DIR = Path(__file__).resolve().parent
FIG_DIR = SCRIPT_DIR.parent / "paper" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Arms grouped by scale.  Each entry: (display_name, glob_prefix, tok_per_step)
# For arms with multiple files, we concatenate all and deduplicate by step.
ARMS = {
    "d768": {
        "tok_per_step": 524288,
        "total_tokens_b": 4.0,
        "arms": OrderedDict([
            ("12G",    {"prefix": "fineweb_A_12G_baseline",          "color": "gray",   "ls": "--", "label": "12G (dense)"}),
            ("Switch", {"prefix": "fineweb_E3_switch_K8",            "color": "#1f77b4", "ls": "--", "label": "Switch K=8"}),
            ("Boltz",  {"prefix": "fineweb_E2_w1w2_sparse_K8",      "color": "#d62728", "ls": "-",  "label": "Boltz K=8"}),
        ]),
    },
    "d1024": {
        "tok_per_step": 524288,
        "total_tokens_b": 7.6,
        "arms": OrderedDict([
            ("12G",    {"prefix": "fineweb_F1_12G_d1024",                     "color": "gray",    "ls": "--", "label": "12G (dense)"}),
            ("Switch", {"prefix": "fineweb_F3_6G1x6S_switch_K8_d1024",       "color": "#1f77b4", "ls": "--", "label": "Switch K=8"}),
            ("Boltz",  {"prefix": "fineweb_F2_6G1x6E_w1w2_sparse_K8_d1024",  "color": "#d62728", "ls": "-",  "label": "Boltz K=8"}),
            ("EGPT",   {"prefix": "fineweb_F5_12N_egpt_d1024",               "color": "#2ca02c", "ls": "-",  "label": "12N EGPT"}),
        ]),
    },
    "d1280": {
        "tok_per_step": 262144,
        "total_tokens_b": 5.6,
        "arms": OrderedDict([
            ("12G",    {"prefix": "fineweb_H1_12G_d1280",                     "color": "gray",    "ls": "--", "label": "12G (dense)"}),
            ("Switch", {"prefix": "fineweb_H3_6G1x6S_switch_K8_d1280",       "color": "#1f77b4", "ls": "--", "label": "Switch K=8"}),
            ("Boltz",  {"prefix": "fineweb_H2_6G1x6E_w1w2_sparse_K8_d1280",  "color": "#d62728", "ls": "-",  "label": "Boltz K=8"}),
        ]),
    },
}


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #

STEP_RE = re.compile(
    r"step = (\d+),\s*train-loss = ([\d.]+),\s*train-lm_loss = ([\d.]+)"
)


def extract_from_files(prefix):
    """Extract (step, lm_loss) pairs from all stderr files matching prefix.

    Multiple files are concatenated; duplicates resolved by keeping the last
    occurrence of each step (from the latest file by job ID).
    """
    pattern = f"{prefix}_*.stderr"
    files = sorted(BSUB_DIR.glob(pattern))
    if not files:
        print(f"  WARNING: no files for {pattern}")
        return []

    step_loss = {}
    for f in files:
        with open(f) as fh:
            for line in fh:
                m = STEP_RE.search(line)
                if m:
                    step = int(m.group(1))
                    lm_loss = float(m.group(3))
                    step_loss[step] = lm_loss  # later file overwrites earlier

    pairs = sorted(step_loss.items())
    if pairs:
        print(f"  {prefix}: {len(pairs)} points, steps {pairs[0][0]}..{pairs[-1][0]}")
    else:
        print(f"  {prefix}: 0 points")
    return pairs


def extract_all():
    """Extract loss curves for all arms at all scales.  Returns nested dict."""
    data = {}
    for scale, cfg in ARMS.items():
        print(f"\n=== {scale} (tok/step={cfg['tok_per_step']}) ===")
        data[scale] = {"tok_per_step": cfg["tok_per_step"], "total_tokens_b": cfg["total_tokens_b"], "arms": {}}
        for name, arm in cfg["arms"].items():
            pairs = extract_from_files(arm["prefix"])
            data[scale]["arms"][name] = {
                "steps": [p[0] for p in pairs],
                "lm_loss": [p[1] for p in pairs],
            }
    return data


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nSaved JSON: {path}")


# --------------------------------------------------------------------------- #
# Plotting -- Loss curves
# --------------------------------------------------------------------------- #

def smooth(y, sigma=5):
    return gaussian_filter1d(np.array(y, dtype=float), sigma=sigma)


def plot_loss_curves(data, out_pdf, out_png):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))

    for ax, (scale, cfg) in zip(axes, ARMS.items()):
        tok_per_step = cfg["tok_per_step"]
        total_b = cfg["total_tokens_b"]
        d_val = scale.replace("d", "")

        for name, arm in cfg["arms"].items():
            arm_data = data[scale]["arms"][name]
            steps = np.array(arm_data["steps"])
            losses = np.array(arm_data["lm_loss"])
            if len(steps) == 0:
                continue
            tokens_b = steps * tok_per_step / 1e9
            smoothed = smooth(losses, sigma=5)

            ax.plot(
                tokens_b, smoothed,
                color=arm["color"],
                linestyle=arm["ls"],
                linewidth=1.5,
                label=arm["label"],
                alpha=0.9,
            )

        ax.set_xlim(left=tok_per_step / 1e9)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Tokens (billions)", fontsize=10)
        ax.set_ylabel("lm_loss (nats)", fontsize=10)
        ax.set_title(f"$d={d_val}$, ${total_b}$B tokens", fontsize=11)
        ax.grid(True, alpha=0.3, which="both")
        ax.tick_params(axis="both", which="major", labelsize=9)
        ax.tick_params(axis="both", which="minor", labelsize=7)

        ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

        ax.legend(loc="upper right", fontsize=7, framealpha=0.8)

    plt.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(out_png, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


# --------------------------------------------------------------------------- #
# Token efficiency heatmap (d=1024)
# --------------------------------------------------------------------------- #

def compute_token_efficiency(data, scale="d1024"):
    """For each pair (A, B), find fraction of B's token budget at which A
    reaches B's final loss.

    Returns dict of dicts: result[A][B] = fraction (or None if A never
    reaches B's final loss).
    """
    scale_data = data[scale]
    tok_per_step = scale_data["tok_per_step"]
    arm_names = list(ARMS[scale]["arms"].keys())

    # Build smoothed curves for each arm
    curves = {}
    for name in arm_names:
        arm_data = scale_data["arms"][name]
        steps = np.array(arm_data["steps"])
        losses = np.array(arm_data["lm_loss"])
        if len(steps) == 0:
            continue
        tokens_b = steps * tok_per_step / 1e9
        smoothed = smooth(losses, sigma=5)
        curves[name] = (tokens_b, smoothed)

    result = {}
    for a_name in arm_names:
        result[a_name] = {}
        if a_name not in curves:
            for b_name in arm_names:
                result[a_name][b_name] = None
            continue

        a_tokens, a_loss = curves[a_name]
        for b_name in arm_names:
            if a_name == b_name:
                result[a_name][b_name] = 1.0
                continue
            if b_name not in curves:
                result[a_name][b_name] = None
                continue

            b_tokens, b_loss = curves[b_name]
            b_final_loss = b_loss[-1]
            b_total_tokens = b_tokens[-1]

            # Find where A's smoothed loss first drops to or below B's final loss
            crossed = np.where(a_loss <= b_final_loss)[0]
            if len(crossed) > 0:
                a_crossing_tokens = a_tokens[crossed[0]]
                result[a_name][b_name] = round(a_crossing_tokens / b_total_tokens, 3)
            else:
                # A never reached B's final loss
                result[a_name][b_name] = None

    return result


def plot_token_efficiency(data, out_pdf, scale="d1024"):
    eff = compute_token_efficiency(data, scale)
    arm_names = list(ARMS[scale]["arms"].keys())
    n = len(arm_names)

    # Build matrix
    matrix = np.full((n, n), np.nan)
    labels_mat = [[""] * n for _ in range(n)]
    for i, a in enumerate(arm_names):
        for j, b in enumerate(arm_names):
            val = eff[a][b]
            if val is not None:
                matrix[i, j] = val
                if i == j:
                    labels_mat[i][j] = "1.0"
                elif val <= 2.0:
                    labels_mat[i][j] = f"{val:.2f}"
                else:
                    labels_mat[i][j] = f"{val:.1f}"
            else:
                labels_mat[i][j] = "n/a"

    fig, ax = plt.subplots(figsize=(5.5, 4.5))

    # Use a diverging colormap centered at 1.0
    vmin, vmax = 0.0, 2.0
    cmap = plt.cm.RdYlGn_r  # red = more tokens needed, green = fewer
    im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")

    # Annotate cells
    for i in range(n):
        for j in range(n):
            color = "white" if (not np.isnan(matrix[i, j]) and (matrix[i, j] > 1.5 or matrix[i, j] < 0.3)) else "black"
            ax.text(j, i, labels_mat[i][j], ha="center", va="center", fontsize=10,
                    fontweight="bold" if i == j else "normal", color=color)

    # Axis labels
    display_names = [ARMS[scale]["arms"][a]["label"] for a in arm_names]
    ax.set_xticks(range(n))
    ax.set_xticklabels(display_names, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(n))
    ax.set_yticklabels(display_names, fontsize=9)
    ax.set_xlabel("Reference arm $B$ (denominator)", fontsize=10)
    ax.set_ylabel("Test arm $A$", fontsize=10)
    ax.set_title("Token efficiency at $d{=}1024$\n(fraction of $B$'s budget where $A$ matches $B$'s final loss)",
                 fontsize=10)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Fraction of B's token budget", fontsize=9)

    plt.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {out_pdf}")


# --------------------------------------------------------------------------- #
# Print summary
# --------------------------------------------------------------------------- #

def print_summary(data):
    """Print final losses and token efficiency findings."""
    print("\n" + "=" * 70)
    print("SUMMARY: Final losses per arm")
    print("=" * 70)
    for scale, cfg in ARMS.items():
        tok_per_step = cfg["tok_per_step"]
        print(f"\n{scale} (tok/step={tok_per_step}):")
        for name in cfg["arms"]:
            arm_data = data[scale]["arms"][name]
            if arm_data["steps"]:
                final_step = arm_data["steps"][-1]
                final_loss = arm_data["lm_loss"][-1]
                final_tokens_b = final_step * tok_per_step / 1e9
                print(f"  {name:10s}: step {final_step:6d}, {final_tokens_b:.2f}B tok, lm_loss = {final_loss:.4f}")

    # Token efficiency at d=1024
    eff = compute_token_efficiency(data, "d1024")
    print(f"\nToken efficiency at d=1024:")
    arm_names = list(ARMS["d1024"]["arms"].keys())
    header = f"{'':12s}" + "".join(f"{n:>10s}" for n in arm_names)
    print(header)
    for a in arm_names:
        row = f"{a:12s}"
        for b in arm_names:
            v = eff[a][b]
            if v is None:
                row += f"{'n/a':>10s}"
            elif v == 1.0:
                row += f"{'1.00':>10s}"
            else:
                row += f"{v:>10.3f}"
        print(row)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    print("Extracting loss curves from bsub logs...")
    data = extract_all()

    json_path = SCRIPT_DIR / "loss_curves_data.json"
    save_json(data, json_path)

    print("\nPlotting loss curves...")
    plot_loss_curves(
        data,
        FIG_DIR / "loss_curves_3scales.pdf",
        FIG_DIR / "loss_curves_3scales.png",
    )

    print("\nPlotting token efficiency heatmap...")
    plot_token_efficiency(
        data,
        FIG_DIR / "token_efficiency_heatmap.pdf",
        scale="d1024",
    )

    print_summary(data)


if __name__ == "__main__":
    main()
