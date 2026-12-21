"""Harmony-aware code extraction for gpt-oss instruct code tasks.

Deterministic fail-closed rule:
  1. if harmony channel markers are present, keep only the text after the
     LAST '<|channel|>final<|message|>' (the model's final answer channel;
     analysis-channel text is deliberation, not the answer); if channel
     markers exist without a final channel, return "" (scored as failed);
  2. among complete fenced code blocks in the final text, take the LAST one
     that defines the task's entry_point function (explain-then-code models
     quote the problem in early fences and may end with non-code fences); if
     no fenced block defines entry_point, return "" (no heuristic fallback);
  3. the extracted block is evaluated standalone against the benchmark tests.

The reference assertions and pass@1 contract are unchanged from lm-eval
0.4.12, with candidate execution delegated to the local fail-closed bubblewrap
sandbox instead of Hugging Face code_eval's unsafe executor.
"""
from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path

# lm-eval loads ``utils.py`` directly from its path with importlib instead of
# importing ``harmony_tasks`` as a package.  Consequently, neither a package-
# relative import nor a bare sibling import is reliable.  Resolve and load the
# frozen scorer by its exact adjacent path so Gate A and runtime use the same
# module regardless of the caller's working directory or PYTHONPATH.
_SANDBOX_PATH = Path(__file__).resolve().with_name("sandbox_code_eval.py")
_SANDBOX_SPEC = importlib.util.spec_from_file_location(
    "acceptmoe_harmony_sandbox_code_eval", _SANDBOX_PATH
)
if _SANDBOX_SPEC is None or _SANDBOX_SPEC.loader is None:
    raise ImportError(f"cannot load frozen code scorer: {_SANDBOX_PATH}")
_SANDBOX = importlib.util.module_from_spec(_SANDBOX_SPEC)
_SANDBOX_SPEC.loader.exec_module(_SANDBOX)
pass_at_k = _SANDBOX.sandbox_pass_at_k
mbpp_pass_at_1 = _SANDBOX.sandbox_pass_at_1

_FINAL = "<|channel|>final<|message|>"
_FENCE = re.compile(r"```(?:python)?[ \t]*\n(.*?)```", re.S)
_STRUCTURAL = re.compile(r"<\|(?:start|end|return|call|channel|message)\|>")


def _harmony_final_text(text: str) -> str:
    """Canonical final answer across both legal transports, fail-closed.

    Raw Harmony content yields the text after the last final-channel marker;
    content
    carrying structural markers but no final channel stays invalid (analysis
    is never used as an answer); marker-free content is the API-normalized
    final message and passes through unchanged.  Reasoning content is never
    consulted.
    """
    if not isinstance(text, str) or not text:
        return ""
    if _FINAL in text:
        final = text.rsplit(_FINAL, 1)[1]
        return re.split(r"<\|(?:end|return|call)\|>", final, maxsplit=1)[0]
    if _STRUCTURAL.search(text):
        return ""
    return text


def extract_harmony_final(resps, docs):
    """lm-eval custom filter that removes all Harmony analysis text."""
    del docs
    return [[_harmony_final_text(r) for r in resp] for resp in resps]


def _defines_entry_point(block: str, entry_point: str | None) -> bool:
    if not entry_point:
        return False
    try:
        tree = ast.parse(block)
    except SyntaxError:
        return False
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == entry_point
        for node in ast.walk(tree)
    )


def _extract(text: str, entry_point: str | None) -> str:
    """Return the last complete, valid fenced program defining entry_point.

    There is deliberately no analysis/plain-text/other-function fallback.
    Empty output is scored as an error by the frozen reference-test execution
    metric.  This prevents either Harmony analysis or an unrelated quoted code
    block from receiving credit.
    """
    text = _harmony_final_text(text)
    blocks = _FENCE.findall(text)
    defining = [
        block for block in blocks
        if _defines_entry_point(block, entry_point)
    ]
    return defining[-1] if defining else ""


def extract_harmony_code(resps, docs):
    return [[_extract(r, doc.get("entry_point")) for r in resp]
            for resp, doc in zip(resps, docs)]


# ---- mbpp (no entry_point field: derive the required function name from
# the first assert in test_list, e.g. "assert similar_elements((3,..." ) ----

def _mbpp_entry_point(doc):
    m = re.search(r"assert\s+(\w+)\s*\(", (doc.get("test_list") or [""])[0])
    return m.group(1) if m else None


def extract_harmony_code_mbpp(resps, docs):
    return [[_extract(r, _mbpp_entry_point(doc)) for r in resp]
            for resp, doc in zip(resps, docs)]


def mbpp_fewshot_samples():
    """Frozen byte-for-byte lm-eval 0.4.12 MBPP first_n exemplars.

    They are embedded instead of importing ``lm_eval.tasks.mbpp.utils``:
    that stock module executes an unsafe code-eval self-test at import time,
    before our sandboxed scorer can take control.
    """
    return [
        {
            "task_id": 2,
            "text": "Write a function to find the similar elements from the given two tuple lists.",
            "code": "def similar_elements(test_tup1, test_tup2):\r\n  res = tuple(set(test_tup1) & set(test_tup2))\r\n  return (res) ",
            "test_list": [
                "assert similar_elements((3, 4, 5, 6),(5, 7, 4, 10)) == (4, 5)",
                "assert similar_elements((1, 2, 3, 4),(5, 4, 3, 7)) == (3, 4)",
                "assert similar_elements((11, 12, 14, 13),(17, 15, 14, 13)) == (13, 14)",
            ],
            "is_fewshot": True,
        },
        {
            "task_id": 3,
            "text": "Write a python function to identify non-prime numbers.",
            "code": "import math\r\ndef is_not_prime(n):\r\n    result = False\r\n    for i in range(2,int(math.sqrt(n)) + 1):\r\n        if n % i == 0:\r\n            result = True\r\n    return result",
            "test_list": [
                "assert is_not_prime(2) == False",
                "assert is_not_prime(10) == True",
                "assert is_not_prime(35) == True",
            ],
            "is_fewshot": True,
        },
        {
            "task_id": 4,
            "text": "Write a function to find the largest integers from a given list of numbers using heap queue algorithm.",
            "code": "import heapq as hq\r\ndef heap_queue_largest(nums,n):\r\n  largest_nums = hq.nlargest(n, nums)\r\n  return largest_nums",
            "test_list": [
                "assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],3)==[85, 75, 65] ",
                "assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],2)==[85, 75] ",
                "assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],5)==[85, 75, 65, 58, 35]",
            ],
            "is_fewshot": True,
        },
    ]

# Frozen lm-eval 0.4.12 Minerva/MATH implementation.  Import it lazily: the
# shared YAML utility module is also loaded by HumanEval and MBPP, which must
# not acquire Minerva's optional sympy/antlr dependency merely to resolve
# their sandboxed scorer.  These transparent forwarders preserve the stock
# functions, arguments and results when the MATH task actually calls them.
def _math_utils():
    from lm_eval.tasks.minerva_math import utils as module

    return module


def math_doc_to_text(*args, **kwargs):
    return _math_utils().doc_to_text(*args, **kwargs)


def math_fewshot_samples(*args, **kwargs):
    return _math_utils().list_fewshot_samples(*args, **kwargs)


def math_process_docs(*args, **kwargs):
    return _math_utils().process_docs(*args, **kwargs)


def math_process_results(*args, **kwargs):
    return _math_utils().process_results(*args, **kwargs)
