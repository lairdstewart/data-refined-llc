"""Compare per-head refined LLCs between the full and no-GitHub models.

    uv run modal run llc/estimate.py::pull --model-name full-oginit4 --dataset pile --out results   # x4
    uv run python llc/compare.py --results results --heads 3,6 --out compare.png

Rows: models. Columns: wrLLC on the Pile, drLLC on GitHub, (GitHub - Pile) / Pile in %.
"""
import argparse, glob, json, os

import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--results", default="results")
p.add_argument("--models", default="full-oginit4,no-GitHub-oginit4")
p.add_argument("--labels", default="full,no-GitHub")
p.add_argument("--layer", type=int, default=1)
p.add_argument("--heads", default="3,6")
p.add_argument("--csv", default="", help="read estimates from this CSV (export_csv) instead of --results")
p.add_argument("--out", default="compare.png")
a = p.parse_args()
models, labels = a.models.split(","), a.labels.split(",")
heads = [int(h) for h in a.heads.split(",")]
colors = ["#c0392b", "#e67e22", "#8e44ad", "#2471a3"]


def series(model, ds, h):
    if a.csv:
        import csv
        return {int(r["step"]): float(r["llc"]) for r in csv.DictReader(open(a.csv))
                if r["model"] == model and r["dataset"] == ds and int(r["layer"]) == a.layer and int(r["head"]) == h}
    rows = [json.load(open(f)) for f in glob.glob(os.path.join(a.results, model, ds, f"L{a.layer}H{h}", "step_*.json"))]
    return {r["step"]: r["llc"] for r in rows}


fig, axes = plt.subplots(len(models), 3, figsize=(12.6, 3.3 * len(models)), squeeze=False, sharex=True)
for row, (model, label) in enumerate(zip(models, labels)):
    for i, h in enumerate(heads):
        pile, gh = series(model, "pile", h), series(model, "github", h)
        for col, s in ((0, pile), (1, gh)):
            xs = sorted(k for k in s if k > 0)
            axes[row][col].plot(xs, [s[k] for k in xs], color=colors[i], lw=1.8, label=f"{a.layer}:{h}")
        xs = sorted(set(pile) & set(gh) - {0})
        axes[row][2].plot(xs, [100 * (gh[k] - pile[k]) / pile[k] for k in xs], color=colors[i], lw=1.8, label=f"{a.layer}:{h}")
    for col, title in enumerate(["The Pile (wrLLC)", "GitHub (drLLC)", "Relative difference (%)"]):
        ax = axes[row][col]
        ax.set_xscale("log")
        ax.set_title(f'"{label}": {title}', fontsize=10)
        if row == len(models) - 1:
            ax.set_xlabel("training step")
    axes[row][2].axhline(0, color="gray", lw=0.8)
    axes[row][0].set_ylabel("refined LLC")
for col in (0, 1, 2):  # same y range across models for each column
    lo = min(axes[r][col].get_ylim()[0] for r in range(len(models)))
    hi = max(axes[r][col].get_ylim()[1] for r in range(len(models)))
    for r in range(len(models)):
        axes[r][col].set_ylim(lo, hi)
axes[0][0].legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(a.out, dpi=200)
print("wrote", a.out)
