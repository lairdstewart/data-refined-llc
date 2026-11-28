"""Start an LLC stage on the deployed `drllc-llc` app; it keeps running after this exits.

    uv run modal deploy llc/estimate.py
    uv run python llc/launch.py --dataset pile --heads 6,7
    uv run python llc/launch.py --dataset github --heads all
    uv run python llc/launch.py --model full-oginit4 --dataset pile --heads 3,6 --max-step 20000
"""
import argparse

import modal

from common import RUNS, STEPS

p = argparse.ArgumentParser()
p.add_argument("--model", default="full", choices=sorted(RUNS))
p.add_argument("--dataset", required=True, choices=["pile", "github"])
p.add_argument("--layer", type=int, default=1)
p.add_argument("--heads", required=True, help="comma-separated head indices, or 'all'")
p.add_argument("--max-step", type=int, default=None, help="only checkpoints up to this step")
a = p.parse_args()
steps = [s for s in STEPS if a.max_step is None or s <= a.max_step]
heads = list(range(8)) if a.heads == "all" else [int(h) for h in a.heads.split(",")]
call = modal.Function.from_name("drllc-llc", "run_stage").spawn(a.model, a.dataset, a.layer, heads, steps)
print(f"started {a.model}/{a.dataset} L{a.layer} heads {heads}, {len(steps)} steps: function call {call.object_id}")
