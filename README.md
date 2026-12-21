# AcceptMoE

<p align="center">
  <strong>AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets for Efficient MoE Speculative Decoding</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
  <a href="https://arxiv.org/abs/2608.02989"><img src="https://img.shields.io/badge/arXiv-2608.02989-b31b1b.svg" alt="arXiv"></a>
  <img src="https://img.shields.io/badge/Venue-AAAI_2027-teal.svg" alt="AAAI 2027">
  <img src="https://img.shields.io/badge/Serving_Stack-SGLang_0.5.12.post1-orange.svg" alt="SGLang">
  <img src="https://img.shields.io/badge/Python-3.10+-green.svg" alt="Python">
</p>

<p align="center">
  Shuang Liang<sup>1</sup>, Hao Mark Chen<sup>1</sup>, Zhiwen Mo<sup>1</sup>, Qianzhou Wang<sup>1</sup>, Guoyu Li<sup>1</sup>, Lingxiao Ma<sup>2</sup>, Wayne Luk<sup>1</sup><br>
  <sup>1</sup>Imperial College London &nbsp;&nbsp; <sup>2</sup>Tile-AI
</p>

---

## Live Side-by-Side Speed Demo (1× RTX 5090, X=48 Offloading)

<p align="center">
  <img src="assets/demo_5090_side_by_side.gif" alt="Live side-by-side capture: SGLang Standard SD vs. AcceptMoE on 1× RTX 5090 with X=48 physical expert offloading, 1.0× real time" width="100%">
</p>

Both panes replay timestamped streamed text chunks from live SGLang `0.5.12.post1` servers at **1.0× real time** (interim token counters are estimated from chunk progress; final token totals, elapsed times, and speedup come from server usage records — no fast-forward or synthetic text):

- **Setup:** `Qwen3-30B-A3B-Instruct-2507` + EAGLE-3 draft (`SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex`, tree 5/10/64), greedy decoding, batch size 1, 256 new tokens, same prompt on both sides.
- **Hardware:** 1× RTX 5090 32 GB with physical CPU-pinned expert offloading, $X{=}48$ of 128 experts resident per layer, eager mode (no CUDA graphs). The two servers were recorded **serially on the same GPU** (baseline stopped before AcceptMoE started) to avoid GPU memory and PCIe contention.
- **This single prompt:** Standard SD **22.18 tok/s** (256 tok in 11.54 s) vs. AcceptMoE **49.35 tok/s** (256 tok in 5.19 s), a **2.23×** speedup. For comparison, the paper's 12-pair mean is **2.06×** (range `1.54×–2.99×`). One prompt is an illustration, not a benchmark; use Path B below for multi-prompt benchmarking.
- **Outputs differ:** AcceptMoE verifies drafts against a reduced expert set, so its greedy continuation diverges from Standard SD after a few lines (accuracy cost: see [Headline Results](#headline-results)). Both panes stop at the 256-token cap, before the function body is complete.
- **Raw traces:** [`assets/traces/demo_baseline_trace.json`](assets/traces/demo_baseline_trace.json) and [`assets/traces/demo_acceptmoe_trace.json`](assets/traces/demo_acceptmoe_trace.json). Regenerate the GIF with `python demos/record_side_by_side_demo.py render --baseline assets/traces/demo_baseline_trace.json --acceptmoe assets/traces/demo_acceptmoe_trace.json --speed-scale 1.0 --fps 10 --out assets/demo_5090_side_by_side.gif`.

---

## Overview

<p align="center">
  <img src="assets/algo1.png" alt="AcceptMoE Method Overview" width="100%">
</p>

**AcceptMoE** constructs a layer- and block-specific verifier expert set without any learned expert predictor or user-supplied expert budget $B$:

1. **Commitment-Weighted Expert Demand:** Weights each draft token's natural top-$k$ target-router mass by $\alpha_t = \hat{p}_{d_t}^{\beta} N_{d_t}^{-1/2}$, using offline-estimated marginal commitment probabilities $\hat{p}_d$ (210 unlabeled train prompts per target–draft pair, held fixed across all tasks).
2. **Effective-Rank Self-Sizing:** Preserves the depth-0 root anchor $A$ and retains $n_{\mathrm{er}} = \lceil \exp(H(q)) \rceil$ non-anchor experts from the residual demand distribution $q$, adapting $|S|$ per verification block without a fixed budget hyperparameter.
3. **Residency-Aware Prefix Pruning (Offloading):** Orders nonresident members $C = S \setminus \mathcal{H}$ by increasing commitment-weighted demand $u_e$ and removes the longest prefix allowed by the natural-assignment removal allowance $a(S)$ and minimum-size constraint $|S'| \ge k$.

<details>
<summary><strong>Click to view verified Residency-Aware Pruning schematic (Eq. 7)</strong></summary>
<p align="center">
  <img src="assets/residency_pruning_diagram.png" alt="Residency-Aware Prefix Pruning Schematic" width="85%">
</p>
</details>

---

## Headline Results

Evaluated across **12 model–task pairs** (Qwen3-30B-A3B-Instruct, Qwen3-Coder-30B-A3B-Instruct, GPT-OSS-120B × GSM8K, MATH500, HumanEval, MBPP) in SGLang `0.5.12.post1` at batch size 1:

| Setting | Metric | Standard SD (Natural) | MoE-Spec-$B_0$ | **AcceptMoE (Ours)** |
|---|---|---:|---:|---:|
| **Accuracy (Full Residency, 12-pair mean)** | Task Acc. (%) | 90.90 | 88.15 | **90.63** (`-0.27 pp` vs. SD; fixed-$B_0$: **90.60**, `+2.45 pp` vs. MoE-Spec) |
| **Accuracy (Offload $X{=}48$, 12-pair mean)** | Task Acc. (%) | — | — | **90.26** (`-0.27 pp` vs. same-stack pruning-off `90.53%`) |
| **Full-Residency Speed (1× RTX PRO 6000 Blackwell)** | Mean Speedup | 1.000× | — | **1.290×** (range `1.217–1.339×`, up to **257 tok/s**) |
| **Physical Offload Speed (1× RTX 5090 32 GB, $X{=}48$)** | Mean Speedup | 1.00× | — | **2.06×** (range `1.54–2.99×`, beats AR & SD on 12/12 pairs) |
| **Offload Traffic (1× RTX 5090, $X{=}48$)** | H2D MiB/tok | 2394 / 2025 / 1243 | — | **633 / 464 / 298** (**`-73.6%` to `-77.1%`**) |
| **Offload Cache Reuse (1× RTX 5090, $X{=}48$)** | Cache Hit Rate (%) | 73.0 / 74.4 / 74.3 | — | **83.8 / 87.0 / 88.5** (**`+10.8` to `+14.2 pp`**) |

<table>
  <tr>
    <td align="center" valign="top" width="50%">
      <img src="assets/hbm_throughput.png" alt="Full-Residency Throughput" width="100%"><br>
      <sub><strong>Full-Residency HBM Throughput (Paper Fig. 2)</strong><br>
      1× NVIDIA RTX PRO 6000 Blackwell (96 GB) · all experts resident in GPU memory · CUDA Graphs enabled · 50 prompts × 256 tokens (3 pooled reps)</sub>
    </td>
    <td align="center" valign="top" width="50%">
      <img src="assets/offload_throughput.png" alt="Physical Offload Throughput" width="100%"><br>
      <sub><strong>Physical Expert-Offloading Throughput (Paper Fig. 3)</strong><br>
      1× NVIDIA RTX 5090 (32 GB, PCIe Gen5 x16) · CPU-pinned expert offloading (<em>X</em>=48 of 128 slots/layer) · eager mode (no CUDA graphs) · 20 prompts × 256 tokens (median of 3 reps)</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="assets/ablations.png" alt="Offload Mechanism and Ablations" width="100%"><br>
  <sub><strong>Offload Mechanism &amp; Ablations (Paper Fig. 4)</strong>: (a, c, d) 1× RTX 5090 physical offloading (<em>X</em>=48, single-rep instrumented runs); (b) 1× H200 full-residency fixed-budget accuracy sweep.</sub>
</p>

---

## Quickstart: Two Separate Workflows

This repository intentionally separates **zero-GPU verification / archived figure replotting (Path A)** from **live GPU LLM benchmarking and full paper reproduction (Path B)**:

| Workflow | Needs GPU & LLM Weights? | What It Actually Runs | Entry Point |
|---|---|---|---|
| **Path A — Zero-GPU Self-Check & Archived Replot** | **No** (~15 s on CPU) | Unit & regression tests, arithmetic audit of archived snapshots in `data/reported/`, synthetic 64-node router walkthrough, and replotting Figures 2–4 from `data/reported/`. | `bash demos/run_demo.sh` |
| **Path B — Live GPU Experiments -> Aggregate -> Plot** | **Yes** (Linux + CUDA + SGLang + model weights) | Boots real SGLang `0.5.12.post1` servers, runs live throughput/H2D/accuracy benchmarks, aggregates raw cells into paper-schema JSONs, and plots **newly reproduced** figures. | `scripts/reproduction/run_experiments.py` |

---

### Path A — Zero-GPU Verification & Archived Figure Reproduction (~15 s, CPU only)

> **Transparency note:** Path A **does not load any LLM weights and does not run GPU inference**. It validates code invariants on CPU, verifies the headline arithmetic of our archived snapshots (`data/reported/`), runs a synthetic router simulation to illustrate Eqs. (1)–(7), and replots Figures 2–4 directly from `data/reported/`.

```bash
git clone https://github.com/IMSeonL/AcceptMoE.git
cd AcceptMoE
# If PyTorch is not yet installed in your environment:
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[viz,dev]"
bash demos/run_demo.sh
```

`demos/run_demo.sh` executes four CPU-only stages into `outputs/demo/`:
1. **Unit & regression tests (CPU):** `pytest -q tests/` + Harmony canonical final-answer regression suite (`scripts/engine_sglang/harmony_tasks/test_canonical_final.py`).
2. **Archived headline arithmetic verification:** `scripts/reproduction/check_reported.py` recomputes every headline ratio and accuracy delta from `data/reported/`.
3. **Synthetic router walkthrough:** `demos/demo_cpu_walkthrough.py` feeds synthetic 64-node router logits (tree depth counts `{0:1, 1:6, 2:14, 3:16, 4:14, 5:13}`) through our real `moe_budget` selector and `expert_offload` LRU slot cache using the frozen Qwen3-Instruct calibration table.
4. **Archived figure replotting:** `scripts/figures/plot_all_figures.py --data-dir data/reported` regenerates Paper Figures 2–4 and the Eq. (7) pruning schematic (`assets/algo1.png` is a static overview schematic).

<p align="center">
  <img src="assets/demo_cpu_walkthrough.png" alt="Zero-GPU Synthetic Router Walkthrough" width="95%">
</p>

---

### Path B — Running Formal GPU Experiments & Plotting Reproduced Results

#### B.1 Prerequisites & Environment

- **Operating System & Sandbox:** Linux (`x86_64`), NVIDIA CUDA `13.0`, and **`bubblewrap`** (`bwrap`, required for sandboxed HumanEval / MBPP code execution in `run_accuracy.py`; install via `sudo apt install bubblewrap`).
- **Python Environment & SGLang Hook:** Install the tested CUDA stack recorded in [`requirements-tested.txt`](requirements-tested.txt) (`sglang==0.5.12.post1`, `torch==2.11.0+cu130`, `transformers==5.6.0`, `lm-eval==0.4.12`, `openai-harmony==0.0.4`, `math-verify==0.9.0`), install this repository, and apply the idempotent source-native HBM hook:

  ```bash
  pip install -e ".[viz,dev]"
  # Override ACCEPTMOE_SGLANG_PYTHON if SGLang lives in a separate virtualenv:
  ACCEPTMOE_SGLANG_PYTHON=/path/to/sglang-venv/bin/python \
    bash patches/SGLang/source_native/apply.sh
  ```

- **Target & EAGLE-3 Draft Models (HuggingFace IDs):**

  | Family (`--family`) | Target Model (HuggingFace) | EAGLE-3 Draft Model (HuggingFace) | Frozen Calibration Table |
  |---|---|---|---|
  | `instruct` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | `lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex` | `data/calibration/qwen3_instruct_tree_5_10_64.json` |
  | `coder` | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | `lmsys/SGLang-EAGLE3-Qwen3-Coder-30B-A3B-Instruct-SpecForge` | `data/calibration/qwen3_coder_tree_5_10_64.json` |
  | `gptoss` | `openai/gpt-oss-120b` | `lmsys/EAGLE3-gpt-oss-120b-bf16` | `data/calibration/gptoss_tree_5_10_64.json` |

- **VRAM Requirements & Reference Hardware:** Any NVIDIA CUDA GPU with sufficient VRAM can run these experiments. Exact throughput and speedups depend on GPU memory bandwidth, compute, and PCIe bandwidth (while task accuracy stays closely aligned modulo minor kernel-level numerical variance).

  | Workload | Required GPU VRAM | Notes & Paper Reference Hardware |
  |---|---|---|
  | **Full-Residency HBM Speed (Fig. 2)** | ≥ 80 GB single GPU (~70 GB Qwen3 BF16; ~75 GB GPT-OSS MXFP4) | Any 80 GB+ GPU (e.g., A100 80 GB, H100, H200, RTX PRO 6000). *Paper reference:* 1× RTX PRO 6000 Blackwell (96 GB). |
  | **Physical Expert Offloading (Fig. 3, Table 2, Fig. 4a/c/d)** | ≥ 24–32 GB single GPU (32 GB fits $X{=}48$; GPT-OSS peak `28.60 GiB`) | Any 24–32 GB+ GPU (e.g., RTX 3090/4090/5090, A6000, L40S). On 24 GB GPUs, lower `--capacity` (e.g., `24` or `32`). GPT-OSS native packed-MXFP4 offloading was validated on Blackwell SM120. *Paper reference:* 1× RTX 5090 (32 GB, PCIe Gen5 x16). |
  | **Full-Residency Accuracy (Table 1, Fig. 4b)** | ≥ 80 GB single GPU | Identical frozen prompts and grading across GPUs. *Paper reference:* 1× H200 NVL (141 GB). |

  *(Scripts run on any CUDA GPU by default and record the observed GPU model and `paper_hardware_match` in each output JSON; pass `--strict-paper-hardware` only if you want scripts to fail closed outside the exact paper GPUs.)*

#### B.2 5-Minute Single-GPU Live Speed & H2D Benchmark (`quick-compare`)

Run `Standard SD` and `AcceptMoE` sequentially on a single GPU (default: 5 frozen HumanEval prompts × 256 tokens, physical offloading), print live throughput speedup + H2D reduction + cache-hit gains, and render `quick_compare.{pdf,png}`:

```bash
python scripts/reproduction/run_experiments.py \
  --suite quick-compare \
  --storage offload \
  --family instruct \
  --instruct-model /path/to/Qwen3-30B-A3B-Instruct-2507 \
  --instruct-draft /path/to/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex \
  --server-python /path/to/sglang-venv/bin/python \
  --gpu 0 --capacity 48 \
  --out-dir outputs/quick_compare \
  --aggregate-and-plot
```

*(Swap `--storage hbm` on an 80 GB+ GPU to benchmark full-residency HBM throughput instead. Add `--n-prompts 20` to run the full 20-prompt offload prompt set.)*

#### B.3 Full Paper Experiment Matrix -> Aggregate -> Plot Reproduced Figures

Create a local `models.json` manifest (keep outside git):

```json
{
  "instruct": {
    "model": "/path/to/Qwen3-30B-A3B-Instruct-2507",
    "draft": "/path/to/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex"
  },
  "coder": {
    "model": "/path/to/Qwen3-Coder-30B-A3B-Instruct",
    "draft": "/path/to/SGLang-EAGLE3-Qwen3-Coder-30B-A3B-Instruct-SpecForge"
  },
  "gptoss": {
    "model": "/path/to/gpt-oss-120b",
    "draft": "/path/to/EAGLE3-gpt-oss-120b-bf16"
  }
}
```

Then run any suite with automatic checkpoint resume (passed cells are skipped unless `--overwrite` is given), aggregate raw cells into paper-schema JSONs, and plot from your **own reproduced data**:

```bash
# 1. Run one or more paper suites on any NVIDIA GPU meeting the VRAM requirements:
#    Available suites: hbm-speed | offload-speed | offload-mechanism | main-accuracy | budget-sweep
python scripts/reproduction/run_experiments.py \
  --suite offload-speed \
  --models-manifest models.json \
  --server-python /path/to/sglang-venv/bin/python \
  --gpu 0 --capacity 48 \
  --out-dir outputs/reproduced/offload

python scripts/reproduction/run_experiments.py \
  --suite offload-mechanism \
  --models-manifest models.json \
  --server-python /path/to/sglang-venv/bin/python \
  --gpu 0 --capacity 48 \
  --out-dir outputs/reproduced/offload

# 2. Aggregate raw cells into paper-schema JSONs (use --allow-partial for subsets):
python scripts/reproduction/aggregate_results.py \
  --cells-dir outputs/reproduced/offload/cells \
  --out-dir outputs/reproduced/offload/aggregated \
  --allow-partial

# 3. Plot figures and compute summary metrics strictly from YOUR reproduced JSONs:
python scripts/figures/plot_all_figures.py \
  --data-dir outputs/reproduced/offload/aggregated \
  --out outputs/reproduced/offload/figures

python scripts/reproduction/check_reported.py \
  --data-dir outputs/reproduced/offload/aggregated
```

*(Pass `--aggregate-and-plot` directly to `run_experiments.py` to run steps 1–3 automatically in one command; pass `--dry-run` to inspect the full command schedule without launching servers.)*

<details>
<summary><strong>Single-cell low-level commands (<code>run_speed.py</code> &amp; <code>run_accuracy.py</code>)</strong></summary>

- **Full-residency HBM throughput cell:**
  ```bash
  python scripts/reproduction/run_speed.py \
    --storage hbm --mode formal --family instruct --method acceptmoe --task humaneval \
    --repetition 1 --model /path/to/target --draft /path/to/eagle3 \
    --accept-rates data/calibration/qwen3_instruct_tree_5_10_64.json \
    --prompts data/prompts/qwen_speed_prompts.json \
    --output outputs/hbm_instruct_humaneval_rep1.json
  ```
- **Physical CPU-pinned offload throughput & H2D mechanism cells:**
  ```bash
  # Timed throughput (stats_mode=minimum):
  python scripts/reproduction/run_speed.py \
    --storage offload --mode formal --family coder --method acceptmoe --task humaneval \
    --repetition 1 --capacity 48 --model /path/to/target --draft /path/to/eagle3 \
    --accept-rates data/calibration/qwen3_coder_tree_5_10_64.json \
    --prompts data/prompts/qwen_speed_prompts.json \
    --output outputs/offload_coder_humaneval_speed_rep1.json

  # H2D traffic, cache hit rate & fetch-stall share (stats_mode=full):
  python scripts/reproduction/run_speed.py \
    --storage offload --mode mechanism --family coder --method acceptmoe --task humaneval \
    --capacity 48 --model /path/to/target --draft /path/to/eagle3 \
    --accept-rates data/calibration/qwen3_coder_tree_5_10_64.json \
    --prompts data/prompts/qwen_speed_prompts.json \
    --output outputs/offload_coder_humaneval_mech.json
  ```
- **Full-split accuracy & fixed-budget sweeps:**
  ```bash
  # Full-residency accuracy (or pass --method acceptmoe-fixed --budget 27 for Fig. 4b sweeps):
  python scripts/reproduction/run_accuracy.py \
    --storage hbm --mode formal --family instruct --method acceptmoe --task humaneval \
    --model /path/to/target --draft /path/to/eagle3 \
    --accept-rates data/calibration/qwen3_instruct_tree_5_10_64.json \
    --output outputs/acc_hbm_instruct_humaneval.json

  # Offload accuracy (--offload-mode physical | shadow | transport-elided;
  # supports --method standard | acceptmoe-no-pruning | acceptmoe):
  python scripts/reproduction/run_accuracy.py \
    --storage offload --offload-mode shadow --mode formal --family instruct --method acceptmoe \
    --task humaneval --model /path/to/target --draft /path/to/eagle3 \
    --accept-rates data/calibration/qwen3_instruct_tree_5_10_64.json \
    --output outputs/acc_offload_instruct_humaneval.json
  ```
</details>

> **Physical-speed safety gate:** `run_speed.py` strictly enforces `master_device="cpu"` and `source="slot_cache"`. The accuracy-only offload modes (`shadow` for Qwen H200 and `transport-elided` for GPT-OSS B6000) are available exclusively in `run_accuracy.py` and rejected by `run_speed.py`. See [docs/PROVENANCE.md](docs/PROVENANCE.md) for the complete hardware, parity, and protocol matrix, and [docs/EXTENDED_RESULTS.md](docs/EXTENDED_RESULTS.md) for extended ablations (component ladder, sampling/IFEval, $X$/$N$/batch sweeps, and sizing-rule comparisons).

#### B.4 Recording a Live Side-by-Side Speed Comparison GIF (1× RTX 5090)

To avoid GPU memory and PCIe contention on a single 32 GB RTX 5090, launch each offload server sequentially (via `scripts/reproduction/runtime.py::boot_physical` or `scripts/engine_sglang/launch_sglang_eagle_offload_server.py` with `--disable-cuda-graph --disable-piecewise-cuda-graph`), record timestamped streamed chunks plus final server usage records, and synchronize both live traces at `t=0` (`1.0×` real-time):

```bash
# 1. Start SGLang Standard SD (offload, X=48) on port 31070, then record:
python demos/record_side_by_side_demo.py record \
  --url http://127.0.0.1:31070 \
  --label "SGLang Baseline (Standard SD)" \
  --sublabel "Natural routing (offload, X=48)" \
  --out outputs/demo_baseline_trace.json

# 2. Stop baseline server, start AcceptMoE (offload, X=48) on port 31070, then record:
python demos/record_side_by_side_demo.py record \
  --url http://127.0.0.1:31070 \
  --label "AcceptMoE (Ours)" \
  --sublabel "Self-sizing + Residency Pruning (offload, X=48)" \
  --out outputs/demo_acceptmoe_trace.json

# 3. Render the synchronized 1.0x real-time split-screen GIF from the two live traces:
python demos/record_side_by_side_demo.py render \
  --baseline outputs/demo_baseline_trace.json \
  --acceptmoe outputs/demo_acceptmoe_trace.json \
  --out outputs/demo_5090_side_by_side.gif
```

---

## Repository Layout

```text
AcceptMoE/
├── moe_budget/                 # Core verifier selector (PyTorch + fused Triton) & SGLang hooks
│   ├── selector.py             # Commitment-weighted demand, Count-B, MoE-Spec-B, AcceptMoE-B
│   ├── rules.py                # Effective-rank self-sizing rule (Eq. 6)
│   ├── triton_selector.py      # CUDA-graph-safe fused Triton selector & masked top-k kernels
│   ├── physical_residency.py   # Residency-aware prefix pruning (Eq. 7; slot_cache + shadow)
│   ├── attach_sglang.py        # SGLang EAGLE-3 adapter & AR observer (SGLang 0.5.12 verify path)
│   ├── sglang_native.py        # Source-native HBM hook (STANDARD / TRITON_KERNEL / BYPASSED)
│   └── telemetry.py            # O(1) incremental Neumaier-compensated diagnostics
├── expert_offload/             # Physical CPU-pinned expert offload & LRU slot cache
│   ├── cache_state.py          # Wave-protected LRU state machine & greedy multi-wave packing
│   ├── slot_cache.py           # BF16 load-time redirection, H2D copy, snapshot control socket
│   └── gptoss_packed.py        # SM120 native packed-MXFP4 offload (cpu & transport-elided cuda)
├── patches/SGLang/             # Minimal idempotent hooks for SGLang 0.5.12.post1
├── data/
│   ├── calibration/            # Frozen depth-indexed commitment tables (3 targets, tree 5/10/64)
│   ├── prompts/                # SHA-256 pinned speed prompts (Qwen & GPT-OSS)
│   ├── protocol/               # Hash-pinned GPT-OSS Harmony Jinja template
│   └── reported/               # Archived paper result snapshots (main, ablations, HBM, offload, sweep, B0)
├── scripts/
│   ├── engine_sglang/          # Server launchers, Harmony tasks, bubblewrap code sandbox
│   ├── reproduction/           # run_experiments.py, aggregate_results.py, run_speed.py, run_accuracy.py, check_reported.py, audit_artifact.py
│   └── figures/                # plot_all_figures.py (--data-dir supports archived or reproduced JSONs)
├── demos/
│   ├── run_demo.sh             # Path A: zero-GPU self-check, synthetic walkthrough & archived replot
│   ├── demo_cpu_walkthrough.py # Synthetic 64-node router educational walkthrough (CPU only)
│   └── record_side_by_side_demo.py  # Live single-GPU SGLang trace recorder & 1.0x split-screen GIF renderer
├── docs/
│   ├── PROVENANCE.md           # Full hardware, execution-mode, parity, and scoring provenance
│   └── EXTENDED_RESULTS.md     # Component ladder, sampling/IFEval, X/N/batch & sizing ablations
├── assets/                     # Paper overview, throughput, ablation, and walkthrough figures
└── tests/                      # Unit, regression, pipeline, telemetry, AR-observer, and CUDA H2D/Triton tests
```

---

## Citation

AcceptMoE has been accepted to **AAAI 2027**. Until the conference proceedings are published, please cite the [arXiv preprint](https://arxiv.org/abs/2608.02989):

```bibtex
@misc{liang2026acceptmoe,
  title         = {AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets for Efficient MoE Speculative Decoding},
  author        = {Shuang Liang and Hao Mark Chen and Zhiwen Mo and Qianzhou Wang and Guoyu Li and Lingxiao Ma and Wayne Luk},
  year          = {2026},
  eprint        = {2608.02989},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2608.02989}
}
```

## License

Released under the [Apache License 2.0](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party dependencies.
