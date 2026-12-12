"""Launch the official sglang HTTP server with expert-granular CPU offload
(expert_offload.slot_cache) and optional §3 budgeting — zero sglang edits.

Config rides --json-model-override-args:
  '{"expert_offload": {"capacity": 64, "stats_path": "/tmp/eo.json"},
    "moe_budget": {...}}'
expert_offload.capacity=0 (or absent) leaves FusedMoE untouched; moe_budget
config is handled by the delegated moe_budget attach exactly as in
launch_sglang_eagle_server.py.

v0 is eager-only: --disable-cuda-graph --disable-piecewise-cuda-graph are
mandatory whenever the slot cache is enabled.
"""
import json
import sys

from sglang.srt.server_args import prepare_server_args
from sglang.srt.entrypoints.http_server import launch_server

import expert_offload.slot_cache as eo

if __name__ == "__main__":
    server_args = prepare_server_args(sys.argv[1:])
    try:
        override = json.loads(server_args.json_model_override_args or "{}")
    except json.JSONDecodeError:
        override = {}
    cache_on = int((override.get("expert_offload") or {}).get("capacity", 0)) > 0
    if cache_on and not server_args.disable_cuda_graph:
        raise SystemExit("expert_offload: launch with --disable-cuda-graph")
    if cache_on and not getattr(server_args, "disable_piecewise_cuda_graph", False):
        raise SystemExit("expert_offload: launch with "
                         "--disable-piecewise-cuda-graph")
    # graph_safe is a selector contract, not a request to enable CUDA
    # graphs.  The two runtime guards above keep the slot cache eager.  A
    # source-native selector may therefore feed its 3-field StandardTopKOutput
    # into the same eager cache interface as the legacy mask path.
    launch_server(server_args,
                  run_scheduler_process_func=eo.run_scheduler_process)
