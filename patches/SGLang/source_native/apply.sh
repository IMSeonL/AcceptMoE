#!/usr/bin/env bash
# Apply the source-native AcceptMoE hooks to an installed or editable SGLang.
# Idempotent: re-running leaves already-patched files unchanged.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON_BIN="${ACCEPTMOE_SGLANG_PYTHON:-python3}"

resolve_sglang_dir() {
  local candidate="${1:-}"
  if [ -z "$candidate" ]; then
    "$PYTHON_BIN" - <<'PY'
import inspect
import os
from pathlib import Path
import sglang

ver = getattr(sglang, "__version__", "")
if ver and ver != "0.5.12.post1" and os.environ.get("ACCEPTMOE_ALLOW_OTHER_SGLANG") != "1":
    raise SystemExit(
        f"Expected sglang==0.5.12.post1, found {ver!r}. "
        "Set ACCEPTMOE_ALLOW_OTHER_SGLANG=1 to override."
    )
print(Path(inspect.getfile(sglang)).resolve().parent)
PY
    return
  fi

  if [ -f "$candidate/srt/layers/moe/topk.py" ]; then
    printf '%s\n' "$candidate"
    return
  fi
  if [ -f "$candidate/sglang/srt/layers/moe/topk.py" ]; then
    printf '%s\n' "$candidate/sglang"
    return
  fi
  if [ -f "$candidate/python/sglang/srt/layers/moe/topk.py" ]; then
    printf '%s\n' "$candidate/python/sglang"
    return
  fi
  echo "cannot find sglang/srt/layers/moe/topk.py under: $candidate" >&2
  return 1
}

SGLANG_DIR="$(resolve_sglang_dir "${1:-}")"
TOPK_PY="$SGLANG_DIR/srt/layers/moe/topk.py"
QWEN3_MOE_PY="$SGLANG_DIR/srt/models/qwen3_moe.py"
GPT_OSS_PY="$SGLANG_DIR/srt/models/gpt_oss.py"

[ -f "$TOPK_PY" ] || { echo "missing $TOPK_PY" >&2; exit 1; }
[ -f "$QWEN3_MOE_PY" ] || { echo "missing $QWEN3_MOE_PY" >&2; exit 1; }
[ -f "$GPT_OSS_PY" ] || { echo "missing $GPT_OSS_PY" >&2; exit 1; }

PYTHONPATH="$ROOT:${PYTHONPATH:-}" "$PYTHON_BIN" - \
  "$TOPK_PY" "$QWEN3_MOE_PY" "$GPT_OSS_PY" <<'PY'
from __future__ import annotations

from pathlib import Path
import sys

topk_path = Path(sys.argv[1])
qwen_path = Path(sys.argv[2])
gpt_oss_path = Path(sys.argv[3])


def write_if_changed(path: Path, text: str) -> None:
    old = path.read_text()
    if old != text:
        path.write_text(text)


topk = topk_path.read_text()

helper = '''_moe_budget_native_import_attempted = False
_moe_budget_native_module = None


def _maybe_moe_budget_native_topk(
    topk_mod,
    hidden_states,
    router_logits,
    *,
    num_token_non_padded=None,
    expert_location_dispatch_info=None,
):
    global _moe_budget_native_import_attempted, _moe_budget_native_module
    if not _moe_budget_native_import_attempted:
        _moe_budget_native_import_attempted = True
        try:
            from moe_budget import sglang_native as _native

            _moe_budget_native_module = _native
        except Exception:
            _moe_budget_native_module = None
    if _moe_budget_native_module is None:
        return None
    return _moe_budget_native_module.maybe_topk_forward(
        topk_mod,
        hidden_states,
        router_logits,
        num_token_non_padded=num_token_non_padded,
        expert_location_dispatch_info=expert_location_dispatch_info,
    )

'''

legacy_helper = '''_moe_budget_native_import_attempted = False
_moe_budget_native_module = None


def _maybe_moe_budget_native_topk(topk_mod, hidden_states, router_logits):
    global _moe_budget_native_import_attempted, _moe_budget_native_module
    if not _moe_budget_native_import_attempted:
        _moe_budget_native_import_attempted = True
        try:
            from moe_budget import sglang_native as _native

            _moe_budget_native_module = _native
        except Exception:
            _moe_budget_native_module = None
    if _moe_budget_native_module is None:
        return None
    return _moe_budget_native_module.maybe_topk_forward(
        topk_mod, hidden_states, router_logits
    )

'''
if legacy_helper in topk:
    topk = topk.replace(legacy_helper, helper, 1)

if ("_maybe_moe_budget_native_topk" not in topk
        and "_maybe_moe_budget_eagle_topk" not in topk):
    anchor = "_is_musa = is_musa()\n\n"
    assert anchor in topk, "topk.py device-flag anchor moved"
    topk = topk.replace(anchor, anchor + helper, 1)

forward_hook = '''    ) -> TopKOutput:
        moe_budget_topk = _maybe_moe_budget_native_topk(
            self,
            hidden_states,
            router_logits,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=expert_location_dispatch_info,
        )
        if moe_budget_topk is not None:
            return self._apply_deepep_waterfill(
                moe_budget_topk, hidden_states.shape[0]
            )

'''
legacy_forward_call = '''        moe_budget_topk = _maybe_moe_budget_native_topk(
            self, hidden_states, router_logits
        )
'''
current_forward_call = '''        moe_budget_topk = _maybe_moe_budget_native_topk(
            self,
            hidden_states,
            router_logits,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=expert_location_dispatch_info,
        )
'''
if legacy_forward_call in topk:
    topk = topk.replace(legacy_forward_call, current_forward_call, 1)

if ("moe_budget_topk = _maybe_moe_budget_native_topk" not in topk
        and "moe_budget_eagle_topk = _maybe_moe_budget_eagle_topk" not in topk):
    anchor = "    ) -> TopKOutput:\n        if self.topk_config.output_format is not None:\n"
    assert anchor in topk, "topk.py forward_cuda anchor moved"
    topk = topk.replace(
        anchor,
        forward_hook + "        if self.topk_config.output_format is not None:\n",
        1,
    )

qwen = qwen_path.read_text()

handle_init = '''        self._moe_budget_native_handle = None
        _moe_budget_raw = getattr(config, "moe_budget", None)
        if (
            isinstance(_moe_budget_raw, dict)
            and _moe_budget_raw.get("integration_mode") == "source_native"
            and _moe_budget_raw.get("method", "off") != "off"
        ):
            from moe_budget.sglang_native import init_budget_handle

            self._moe_budget_native_handle = init_budget_handle(self, config)

'''
if ("_moe_budget_native_handle" not in qwen
        and "_moe_budget_eagle_handle" not in qwen):
    anchor = "        self.capture_aux_hidden_states = False\n"
    assert anchor in qwen, "qwen3_moe.py handle-init anchor moved"
    qwen = qwen.replace(anchor, anchor + handle_init, 1)

forward_old = '''        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
'''
forward_new = '''        if self._moe_budget_native_handle is None:
            hidden_states = self.model(
                input_ids,
                positions,
                forward_batch,
                input_embeds,
                pp_proxy_tensors=pp_proxy_tensors,
            )
        else:
            from moe_budget.sglang_native import forward_context

            with forward_context(self._moe_budget_native_handle, forward_batch):
                hidden_states = self.model(
                    input_ids,
                    positions,
                    forward_batch,
                    input_embeds,
                    pp_proxy_tensors=pp_proxy_tensors,
                )
'''
if ("forward_context(self._moe_budget_native_handle" not in qwen
        and "forward_context(self._moe_budget_eagle_handle" not in qwen):
    assert forward_old in qwen, "qwen3_moe.py forward model-call anchor moved"
    qwen = qwen.replace(forward_old, forward_new, 1)

# GPT-OSS uses the same CausalLM-level forward seam as Qwen3-MoE. Its MXFP4
# backend consumes BypassedTopKOutput, so the hook masks logits and then
# returns to the stock fused-expert path.
gpt_oss = gpt_oss_path.read_text()
if "_moe_budget_native_handle" not in gpt_oss:
    anchor = "        self.capture_aux_hidden_states = False\n"
    assert anchor in gpt_oss, "gpt_oss.py handle-init anchor moved"
    gpt_oss = gpt_oss.replace(anchor, anchor + handle_init, 1)

if "forward_context(self._moe_budget_native_handle" not in gpt_oss:
    assert forward_old in gpt_oss, "gpt_oss.py forward model-call anchor moved"
    gpt_oss = gpt_oss.replace(forward_old, forward_new, 1)

# All anchors validated in memory — now commit all three files together.
write_if_changed(topk_path, topk)
write_if_changed(qwen_path, qwen)
write_if_changed(gpt_oss_path, gpt_oss)

print(f"[patches/SGLang/source_native] patched {topk_path}")
print(f"[patches/SGLang/source_native] patched {qwen_path}")
print(f"[patches/SGLang/source_native] patched {gpt_oss_path}")
PY

PYTHONPATH="$ROOT:${PYTHONPATH:-}" "$PYTHON_BIN" -m py_compile \
  "$TOPK_PY" "$QWEN3_MOE_PY" "$GPT_OSS_PY"
echo "[patches/SGLang/source_native] done"
