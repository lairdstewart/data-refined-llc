"""Training-loss curves for the seed-4 pair: seed-4 full vs seed-4 no-GitHub.

Reads /vol/runs/<run>/losses.txt (one training loss per step, 50,000 lines) through
a CPU Modal function, since `modal volume get` is blocked in some environments.
train.py restores the loss list from resume.pt when it resumes, so each losses.txt
already covers steps 1 to 50,000 across the resume at step 20,000; this script
checks that the length is exactly 50,000.

The training loss at step s is the mean next-token cross-entropy (nats/token) on
that step's batch of 100 sequences. Because both runs read the same rows in the
same order (see README.md), step s of the two runs sees nearly the same text.

    uv run modal run training/plot_losses.py --out seed4_losses.png
"""
import modal

APP = modal.App("drllc-losses")
VOL = modal.Volume.from_name("data-refined-llc")
RUNS = {"seed-4 full": "tetrahedron-3m-oginit4-full",
        "seed-4 no-GitHub": "tetrahedron-3m-oginit4-nogithub"}
STEPS = 50_000
WINDOW = 500  # centered moving-average window, in steps


@APP.function(image=modal.Image.debian_slim(python_version="3.11"), volumes={"/vol": VOL}, timeout=300)
def read_losses(run: str) -> list[float]:
    return [float(x) for x in open(f"/vol/runs/{run}/losses.txt").read().split()]


def smooth(x, w):
    """Centered moving average; returns (steps, values) for windows fully inside the run."""
    import numpy as np
    v = np.convolve(x, np.ones(w) / w, mode="valid")
    steps = np.arange(1, len(x) + 1)[w // 2: w // 2 + len(v)]
    return steps, v


@APP.local_entrypoint()
def main(out: str = "seed4_losses.png", csv: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    raw = {}
    for label, run in RUNS.items():
        raw[label] = np.array(read_losses.remote(run))
        assert len(raw[label]) == STEPS, (run, len(raw[label]))
    if csv:
        np.savetxt(csv, np.column_stack([np.arange(1, STEPS + 1)] + list(raw.values())), delimiter=",",
                   header="step," + ",".join(raw), comments="", fmt=["%d", "%.6f", "%.6f"])

    full, nogh = raw["seed-4 full"], raw["seed-4 no-GitHub"]
    colors = {"seed-4 full": "#257de0", "seed-4 no-GitHub": "#f47230"}
    fig, (ax, axd) = plt.subplots(2, 1, figsize=(7, 5.2), sharex=True, height_ratios=[3, 1.3],
                                  gridspec_kw={"hspace": 0.08})
    for label, x in raw.items():
        s, v = smooth(x, WINDOW)
        ax.plot(s, v, color=colors[label], lw=1.6, label=label)
    ax.set_ylabel("training loss (nats/token)")
    ax.set_ylim(3.1, 4.2)
    ax.text(0.99, 0.02, f"y-axis cut at 4.2; step-1 loss {full[0]:.2f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color="#666666")
    ax.legend(frameon=False, title=f"{WINDOW}-step moving average", title_fontsize=9, fontsize=9)

    s, d = smooth(nogh - full, WINDOW)
    axd.axhline(0, color="#9c9c9c", lw=0.8)
    axd.plot(s, d, color="#333333", lw=1.2)
    axd.set_ylabel("no-GitHub − full\n(nats/token)", fontsize=9)
    axd.set_xlabel("training step")
    lim = 1.1 * np.abs(d[s >= 2000]).max()
    axd.set_ylim(-lim, lim)
    axd.set_xlim(0, STEPS)
    for a in (ax, axd):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e6e6", lw=0.6)
    fig.savefig(out, dpi=200, bbox_inches="tight")

    for lo, hi in [(9_001, 10_000), (19_001, 20_000), (29_001, 30_000), (49_001, 50_000)]:
        f, n = full[lo - 1:hi].mean(), nogh[lo - 1:hi].mean()
        print(f"steps {lo}-{hi}: full {f:.4f}, no-GitHub {n:.4f}, no-GitHub - full {n - f:+.4f}")
    print(f"wrote {out}")
