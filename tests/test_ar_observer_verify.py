"""AR observer records once per verify on the sglang 0.5.12 verify() path."""
import json
import sys
import types
from types import SimpleNamespace

import torch

import moe_budget.attach_sglang as A


def _install(monkeypatch, tmp_path, calls_sample_inside_verify):
    class Out:
        def __init__(self, correct):
            self.num_correct_drafts_per_req_cpu = correct

    class FakeVerifyInput:
        def __init__(self, seq_len, n):
            self.draft_token_num = n
            # tree positions: root at seq_len, then depths 1,1,2 (n=4)
            self.positions = torch.tensor([seq_len, seq_len + 1, seq_len + 1, seq_len + 2])

        def sample(self, batch, logits_output, vocab_mask=None):
            return None, torch.tensor([3]), None

        def verify(self, batch, logits_output, allocator, page_size, vocab_mask=None):
            if calls_sample_inside_verify:
                self.sample(batch, logits_output)
            batch.seq_lens.add_(3)  # verify advances seq_lens in place
            return Out([2])

    mod = types.ModuleType("sglang.srt.speculative.eagle_info")
    mod.EagleVerifyInput = FakeVerifyInput
    for name in ("sglang", "sglang.srt", "sglang.srt.speculative"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative.eagle_info", mod)
    path = tmp_path / "raw.json"
    monkeypatch.setenv("MOE_AR_OBSERVE_PATH", str(path))
    monkeypatch.setenv("MOE_AR_FLUSH_EVERY", "1")
    monkeypatch.setattr(A, "_AR_INSTALLED", False)
    args = SimpleNamespace(speculative_num_steps=2, speculative_eagle_topk=2,
                           speculative_num_draft_tokens=4)
    A.maybe_install_ar_observer(args)
    return FakeVerifyInput, path


def _run(monkeypatch, tmp_path, inside):
    cls, path = _install(monkeypatch, tmp_path, inside)
    batch = SimpleNamespace(seq_lens=torch.tensor([10]))
    cls(10, 4).verify(batch, None, None, 1)
    return json.loads(path.read_text())


def test_verify_path_records_pre_verify_depths(monkeypatch, tmp_path):
    raw = _run(monkeypatch, tmp_path, inside=False)
    assert raw["proposed_by_depth"] == {"0": 1, "1": 2, "2": 1}
    assert raw["accepted_by_depth"] == {"0": 1, "1": 1, "2": 1}  # L = 2 + 1
    assert raw["verify_steps"] == 1


def test_sample_inside_verify_is_not_double_counted(monkeypatch, tmp_path):
    raw = _run(monkeypatch, tmp_path, inside=True)
    assert raw["verify_steps"] == 1
    assert raw["proposed_by_depth"] == {"0": 1, "1": 2, "2": 1}
