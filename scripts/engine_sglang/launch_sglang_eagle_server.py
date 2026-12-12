"""Launch the OFFICIAL sglang HTTP server with §3 budgeting attached to the
EAGLE3 verify-tree MoE router — zero sglang edits (official
`run_scheduler_process_func` kwarg + ModelRegistry override).

Run with the sglang venv python and PYTHONPATH=<repo>. Config rides
`--json-model-override-args '{"moe_budget":{...}}'`; method=off (or no override)
passes no budget config, keeps stock ModelRegistry classes, and installs no TopK
mask.

CUDA-graph paths are disabled by default for the legacy attach path.  A narrow
graph-safe experimental mode may opt in with
`{"moe_budget": {"graph_safe": true, ...}}`.
"""
import json
import sys

from sglang.srt.server_args import prepare_server_args
from sglang.srt.entrypoints.http_server import launch_server

import moe_budget.attach_sglang as ab

if __name__ == "__main__":
    server_args = prepare_server_args(sys.argv[1:])
    try:
        override = json.loads(server_args.json_model_override_args or "{}")
    except json.JSONDecodeError:
        override = {}
    budget = override.get("moe_budget") or {}
    graph_safe = bool(budget.get("graph_safe", False))
    if not graph_safe and not server_args.disable_cuda_graph:
        raise SystemExit("moe_budget: launch with --disable-cuda-graph")
    if not graph_safe and not getattr(server_args, "disable_piecewise_cuda_graph", False):
        raise SystemExit("moe_budget: launch with --disable-piecewise-cuda-graph "
                         "(0.5.13 torch.compile/piecewise path bypasses the seam)")
    launch_server(server_args,
                  run_scheduler_process_func=ab.run_scheduler_process)
