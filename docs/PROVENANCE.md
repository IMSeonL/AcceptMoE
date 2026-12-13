# Experimental Provenance & Reproducibility Guide

This document records the exact hardware, execution paths, calibration data,
and protocol details behind every table and figure in the AcceptMoE AAAI 2027
paper.

## 1. Execution & Hardware Provenance Matrix

| Paper Evidence | Hardware | Execution Stack | Key Protocol Notes | Reproduction Command |
|---|---|---|---|---|
| **Table 1 — Full-residency accuracy (6 rows)** | 1× NVIDIA H200 NVL (141 GB) | SGLang 0.5.12.post1, source-native HBM hook (`integration_mode=source_native`) | Full benchmark splits (`1319/500/164/500`), greedy decoding (`T=0`), EAGLE-3 tree `(steps=5, topk=10, nodes=64)`. | `scripts/reproduction/run_accuracy.py --storage hbm --mode formal ...` |
| **Table 1 — `AcceptMoE (Offload)` (Qwen3, 8 pairs)** | 1× NVIDIA H200 NVL (141 GB) | Eager adapter (`forward_patch`), in-backend dry-cache LRU tracker (`source=shadow`, `X=48`) | Evaluates the exact same LRU state machine and Eq. (7) pruning rule across `TARGET_VERIFY` passes while keeping full weights in HBM so full-split scoring is tractable; cache starts empty and persists across requests. | `scripts/reproduction/run_accuracy.py --storage offload --offload-mode shadow --mode formal ...` |
| **Table 1 — `AcceptMoE (Offload)` (GPT-OSS, 4 pairs)** | 1× NVIDIA RTX PRO 6000 Blackwell (96 GB, SM120) | Eager adapter (`forward_patch`) + real packed-MXFP4 slot cache (`X=48`) with GPU-resident masters (`master_device=cuda`) | Relocates byte-identical packed masters to GPU to elide PCIe wait while executing the exact SM120 packed slot-cache waves and kernels; `max_gen_toks=16384`, `max_total_tokens=20480` to fit 96 GB. | `scripts/reproduction/run_accuracy.py --storage offload --offload-mode transport-elided --mode formal ...` |
| **Table 1 — $\tau$ (mean accepted length)** | 1× NVIDIA RTX PRO 6000 Blackwell (96 GB) | Source-native HBM hook, CUDA Graphs enabled | Taken from the 50-prompt × 256-token (EOS ignored) full-residency throughput runs. | `scripts/reproduction/run_speed.py --storage hbm --mode formal ...` |
| **Figure 2 — Full-residency throughput (`1.290×`)** | 1× NVIDIA RTX PRO 6000 Blackwell (96 GB) | SGLang 0.5.12.post1, source-native, CUDA Graphs enabled, overlap disabled | 50 frozen prompts (doc 50 warm-up, docs 0–49 timed), 256 tokens/prompt, EOS ignored, 3 fresh-server reps pooled (`sum(tokens)/sum(wall_s)`). | `scripts/reproduction/run_speed.py --storage hbm --mode formal ...` |
| **Figure 3 — Physical offload throughput (`2.06×`)** | 1× NVIDIA GeForce RTX 5090 (32 GB, PCIe Gen5 x16) | Eager physical pinned-CPU slot cache (`master_device=cpu`, `X=48`, `stats_mode=minimum`) | **100% real CPU-to-GPU physical transfers.** 20 frozen prompts, 256 tokens/prompt, EOS ignored, median of 3 fresh-server reps. `max_total_tokens`: `8192` (Qwen), `4096` (GPT-OSS). Peak GPU memory on GPT-OSS-120B (`X=48`) is `28.60 GiB` (`21.33 GiB` packed MXFP4 slots). | `scripts/reproduction/run_speed.py --storage offload --mode formal ...` |
| **Table 2 & Figure 4(a,c,d) — H2D traffic, hit rate & fetch stall** | 1× NVIDIA GeForce RTX 5090 (32 GB) | Same physical pinned-CPU slot cache with `stats_mode=full` | Separate single-rep instrumented runs (excluded from timing). `fetch_stall_s` measures host wall time inside `_ensure` including CUDA stream queue drain (upper bound on pure H2D wait). | `scripts/reproduction/run_speed.py --storage offload --mode mechanism ...` |
| **Figure 4(b) — Fixed-budget sweep** | 1× NVIDIA H200 NVL (141 GB) | Source-native HBM hook, `acceptmoe-fixed --budget B` | 5 code model–task pairs swept across fixed `B` with membership rule held fixed. | `scripts/reproduction/run_accuracy.py --storage hbm --mode formal --method acceptmoe-fixed --budget B ...` |

> **Hard safety guarantee in code:** `scripts/reproduction/run_speed.py` strictly enforces `master_device="cpu"`, `source="slot_cache"`, and paper KV limits. Neither `shadow` nor `transport-elided` (`master_device="cuda"`) is permitted in speed or H2D traffic measurements.

---

## 2. Protocol Notes & Engineering Details

### Calibration of Commitment Probabilities ($\hat{p}_d$)
- Frozen tables live in `data/calibration/{qwen3_instruct,qwen3_coder,gptoss}_tree_5_10_64.json`.
- Each table is calibrated once per target–draft–tree pair using **210 unlabeled training-split prompts** (70 each from GSM8K train, Hendrycks MATH train, and MBPP sanitized train) under greedy Standard SD natural routing (`~20k–34k` verified trees per target), and held fixed across all four evaluation benchmarks (HumanEval is completely outside the calibration mixture).
- Prompt formatting during calibration: `raw` with `max_new_tokens=2048` (Qwen3-Instruct), `raw` with `max_new_tokens=512` (Qwen3-Coder), and `chat-template` with `max_new_tokens=2048` (GPT-OSS).

### Matched-Budget $B_0$ Selection (`data/reported/b0_freeze.json`)
- Formula: `B0 = floor(mean selected expert-set size over verifier-layer calls + 0.5)`.
- Protocol: Measured on the first 100 evaluation prompts; if the first-50 and second-50 halves round to the same integer (10 of 12 pairs), `n=100` is used. For the 2 pairs whose halves disagreed (`Qwen3-Coder/MBPP` and `Qwen3-Instruct/MATH500`), an intermediate `n=200` split diagnostic (first 200 vs. remaining 300 prompts, logged as `half1_source: "n200"`) was inspected before freezing $B_0$ from the full 500-prompt split (`extended_n500`).
- All 12 values were frozen prior to running fixed-budget accuracy evaluations, using only selector traces (never task scores).

### Offload Accuracy Parity & Persistent-Cache Variance
- **Transport-invariance (GPT-OSS):** Relocating packed MXFP4 masters from pinned CPU memory to GPU memory (`master_device="cuda"`) changes *when* bytes arrive, not *which* bytes arrive, preserving exact routing decisions, wave splits, cache transitions, and completions.
- **Dry-cache LRU shadow (Qwen):** Executes the same `LayerSlotState` LRU transitions and Eq. (7) pruning rule during `TARGET_VERIFY` (note: physical `slot_cache` also touches the cache during prompt prefill/`EXTEND`, whereas `shadow` hooks verification passes only). Verified policy-identical at full capacity (`X=128`) and on Qwen3-Coder at `X=28`; under heavy multi-wave splitting (`X=28` Qwen3-Instruct), minor fused-kernel floating-point drift can occur without any LRU state-machine mismatch.
- **Persistent cache & single-draw variance:** Each layer's LRU slot cache initializes empty at server startup and persists across requests without resetting. As a result, a single numerical tie flip early in a benchmark split can alter downstream cache state; e.g., an identical-config replicate of GPT-OSS/HumanEval (`X=48`, pruning on) shifted from `90.24%` to `92.68%` (`+2.44 pp`), corresponding to `~0.73 pp` standard error on a four-task mean.
- **Same-stack pruning reference (`nosub`):** Table 1's `AcceptMoE (Offload)` row (`90.26%` mean) runs on the eager offload stack, where the same selector with pruning disabled scores `90.53%` mean (`-0.27 pp` pruning delta; see `data/reported/accuracy_ablations.json`).

### Scoring Details
- **MoE-Spec baseline (`masstk_topb`):** Implemented using top-$k$-restricted router mass $\sum_t r_{t,e}\mathbf{1}[e\in K_t]$ (`mass_renorm=False`), which is substantially stronger than summing full-softmax probabilities across all $E$ experts (`88.15%` vs. `69.3%` mean accuracy across the 12 pairs).
- **GPT-OSS Harmony scoring:** All four GPT-OSS benchmarks (GSM8K, MATH500, HumanEval, MBPP — across every baseline and AcceptMoE arm uniformly) format prompts with the frozen Jinja template (`data/protocol/gptoss_harmony_template_20260724.jinja`) and extract the final Harmony channel via `scripts/engine_sglang/harmony_tasks/utils.py` (covered by regression tests in `scripts/engine_sglang/harmony_tasks/test_canonical_final.py`).
- **Sandboxed code evaluation:** HumanEval and MBPP execute generated completions inside isolated `bubblewrap` sandboxes (`scripts/engine_sglang/harmony_tasks/sandbox_code_eval.py`) with per-document audit logs.

### Software Stack
- PyTorch `2.11.0+cu130`, CUDA `13.0`, SGLang `0.5.12.post1`, `openai-harmony 0.0.4`, `lm-eval 0.4.12`, `transformers 5.6.0` (exact pins in `requirements-tested.txt`).
