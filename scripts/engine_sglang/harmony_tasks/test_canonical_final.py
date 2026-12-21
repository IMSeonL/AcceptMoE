#!/usr/bin/env python3
"""Regression suite for gptoss_harmony_content_normalization_v2_20260724.

Runs standalone (python3 test_canonical_final.py) against the adjacent
utils.py, loaded exactly the way lm-eval loads it (importlib by path).
Every case from the protocol's mandatory table must pass, plus the
adversarial, arm-symmetry and code-task fail-closed requirements.
"""
import importlib.util
import sys
from pathlib import Path

_UTILS_PATH = Path(__file__).resolve().with_name("utils.py")
_SPEC = importlib.util.spec_from_file_location("harmony_utils_under_test",
                                               _UTILS_PATH)
utils = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(utils)

ANALYSIS = "<|channel|>analysis<|message|>deliberation text 222<|end|>"
RAW = (ANALYSIS
       + "<|start|>assistant<|channel|>final<|message|>222<|return|>")
SPLIT = "222"
TWO_FINALS = (
    "<|channel|>final<|message|>111<|end|>"
    "<|start|>assistant<|channel|>final<|message|>222<|return|>")

CODE = "def add(a, b):\n    return a + b\n"
FENCED = f"Explanation.\n```python\n{CODE}```\nDone."
RAW_CODE = (ANALYSIS + "<|start|>assistant<|channel|>final<|message|>"
            + FENCED + "<|return|>")
ANALYSIS_WITH_CODE = ("<|channel|>analysis<|message|>plan:\n```python\n"
                      + CODE + "```<|end|>")

failures = []


def check(name, actual, expected):
    if actual != expected:
        failures.append(f"{name}: {actual!r} != {expected!r}")
        print(f"FAIL {name}")
    else:
        print(f"PASS {name}")


scalar = utils._harmony_final_text
check("raw harmony -> last final", scalar(RAW), "222")
check("split transport passthrough", scalar(SPLIT), "222")
check("analysis only -> empty", scalar(ANALYSIS), "")
check("multiple finals -> last", scalar(TWO_FINALS), "222")
check("empty -> empty", scalar(""), "")
check("non-string -> empty", scalar(None), "")
check("structural no final -> empty",
      scalar("<|start|>assistant<|message|>x"), "")
check("adversarial analysis answer -> empty",
      scalar("<|channel|>analysis<|message|>the answer is 222<|end|>"), "")
check("raw==split byte-identical", scalar(RAW), scalar(SPLIT))

# lm-eval filter entry points (task-level: gsm8k_harmony and
# minerva_math500_harmony share extract_harmony_final as their first stage).
check("filter scalar raw",
      utils.extract_harmony_final([[RAW]], [None]), [["222"]])
check("filter scalar split",
      utils.extract_harmony_final([[SPLIT]], [None]), [["222"]])

# humaneval task-level
doc_he = {"entry_point": "add"}
check("code raw harmony", utils.extract_harmony_code([[RAW_CODE]], [doc_he]),
      [[CODE]])
check("code split transport", utils.extract_harmony_code([[FENCED]], [doc_he]),
      [[CODE]])
check("code raw==split byte-identical",
      utils.extract_harmony_code([[RAW_CODE]], [doc_he]),
      utils.extract_harmony_code([[FENCED]], [doc_he]))
check("code analysis-only fail-closed",
      utils.extract_harmony_code([[ANALYSIS_WITH_CODE]], [doc_he]), [[""]])

# mbpp task-level
doc_mbpp = {"test_list": ["assert add(1, 2) == 3"]}
check("mbpp raw harmony",
      utils.extract_harmony_code_mbpp([[RAW_CODE]], [doc_mbpp]), [[CODE]])
check("mbpp split transport",
      utils.extract_harmony_code_mbpp([[FENCED]], [doc_mbpp]), [[CODE]])
check("mbpp analysis-only fail-closed",
      utils.extract_harmony_code_mbpp([[ANALYSIS_WITH_CODE]], [doc_mbpp]),
      [[""]])

# analysis-content invariance: varying analysis-channel text (even with
# conflicting answers) must not affect the extracted final answer.
RAW_ALT_ANALYSIS = (
    "<|channel|>analysis<|message|>wrong 999<|end|>"
    "<|start|>assistant<|channel|>final<|message|>222<|return|>"
)
RAW_OTHER_ANALYSIS = (
    "<|channel|>analysis<|message|>different deliberation 000<|end|>"
    "<|start|>assistant<|channel|>final<|message|>222<|return|>"
)
check("analysis invariance (wrong 999 -> 222)",
      scalar(RAW_ALT_ANALYSIS), "222")
check("analysis invariance (varying analysis matches)",
      scalar(RAW_ALT_ANALYSIS), scalar(RAW_OTHER_ANALYSIS))

if failures:
    print(f"REGRESSION_FAIL ({len(failures)})")
    sys.exit(1)
print("REGRESSION_PASS")
