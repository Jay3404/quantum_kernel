"""Render exact-revision cost and geometry figures from aggregate CSV files."""
import argparse
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "credit-kernel-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = dict(hmeq="HMEQ", taiwan="Taiwan", german_numeric="German Numeric", south_german="South German")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "results/revision_exact")
    parser.add_argument("--geometry-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = pd.read_csv(args.input_dir / "metric_summary.csv", keep_default_na=False)
    if "context_dataset" in summary:
        summary = summary.rename(columns={"context_dataset": "dataset"})
    geometry = pd.read_csv(args.geometry_csv or args.input_dir / "matched_geometry_primary.csv")
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    for dataset in summary.dataset.unique():
        selected = summary[(summary.dataset == dataset) & (summary.rho == 5) & (summary.role == "selected") &
            (summary.context_kind == "kernel") & (summary.context_arm == "actual") &
            (summary.context_normalization == "reference7") & summary.context_teacher.isin(["none", "gbdt"])]
        rows = []
        for kernel in ["RBF-SVM", "QSVC"]:
            for method in ["baseline", "sg", "ra"]:
                row = selected[(selected.context_kernel == kernel) & (selected.context_method == method)].iloc[0]
                rows.append((kernel + " " + {"baseline": "baseline", "sg": "Soft Gate", "ra": "Rank Append"}[method], row))
        fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
        ax.barh(np.arange(6), [r.cost_mean for _, r in rows], xerr=[r.cost_sd for _, r in rows],
                color=["#888888", "#009e73", "#d55e00"] * 2, capsize=3, height=.65)
        ax.set_yticks(np.arange(6), [name for name, _ in rows])
        ax.invert_yaxis()
        ax.set_xlabel("Test cost (5FN + FP), mean +/- sample SD")
        ax.set_title(NAMES[dataset])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.15)
        ax.set_axisbelow(True)
        for suffix in ["png", "pdf"]:
            fig.savefig(args.output_dir / f"{dataset}_cost.{suffix}", dpi=220)
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, diagnostic in zip(axes, ["alignment_actual_delta", "effective_rank_actual_delta"]):
            for kernel, marker in [("RBF-SVM", "o"), ("QSVC", "s")]:
                for method, color in [("sg", "#009e73"), ("ra", "#d55e00")]:
                    rows = geometry[(geometry.dataset == dataset) & (geometry.kernel == kernel) & (geometry.method == method)]
                    ax.scatter(rows[diagnostic], rows.matched_backbone_cost_reduction,
                        marker=marker, color=color, s=26, alpha=.75, label=kernel + " " + method.upper())
            ax.axhline(0, color="#444444", linewidth=.8)
            ax.axvline(0, color="#999999", linewidth=.6)
            ax.set_xlabel("Alignment: actual - matched base" if diagnostic.startswith("alignment") else "Effective rank: actual - matched base")
            ax.set_ylabel("Cost: matched base - actual")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.15)
        axes[0].legend(frameon=False, fontsize=8)
        for suffix in ["png", "pdf"]:
            fig.savefig(args.output_dir / f"{dataset}_geometry_cost.{suffix}", dpi=220)
        plt.close(fig)
    print("rendered cost/geometry figures; no fitting or new tests")


if __name__ == "__main__":
    main()
