# Extended Ablations & Supplementary Evaluation Results

To keep the 7-page AAAI camera-ready paper concise and focused on the core
method, this document summarizes extended ablations and generalization studies
conducted on the same serving stack.

## 1. Component Attribution Ladder (12 Model–Task Pairs at $B_0$)

Starting from unanchored `MoE-Spec-B` (`88.15%` mean across 12 pairs) and
adding AcceptMoE's components cumulatively at identical fixed budget $B_0$:

| Step | Configuration | Mean Δ vs. previous (12 pairs) | Notes |
|---|---|---:|---|
| 0 | `MoE-Spec-B` (top-$k$ mass, no anchor) | — | `88.15%` mean (full-softmax reading scores `69.3%`) |
| 1 | `+ Root anchor` | `+1.08 pp` | 95% bootstrap CI `[+0.24, +1.87]` |
| 2 | `+ Commitment weighting` ($\hat{p}_d^\beta$) | **`+1.17 pp`** | 95% CI `[+0.42, +1.92]`; `191/135` paired wins/losses |
| 3 | `+ Level-width scaling` ($N_d^{-1/2}$) | `+0.12 pp` | Separate ablation step; main Table 1 `AcceptMoE-B` is `90.60%` (`+2.45 pp` vs. `MoE-Spec-B`; `0.08 pp` difference reflects independent rerun variance) |

- **Self-sized factorial ablation (`data/reported/accuracy_ablations.json`, 12 pairs):** Relative to self-sized `AcceptMoE` (`90.63%`), removing the root anchor changes mean accuracy by `-0.81 pp`, removing level-width normalization changes it by `+0.10 pp`, and removing both changes it by `-0.89 pp`.

- **Uncalibrated depth-decay control:** Replacing empirical $\hat{p}_d$ with geometric decay $\gamma^d$ ($\gamma \in \{0.2, 0.5\}$) degrades accuracy by `0.6–7.3 pp` on tested pairs.
- **Sensitivity to $(\beta, N_d^\alpha)$ (Qwen3-Instruct / MBPP, $B_0=30$):** Across the full $3\times 3$ grid ($\beta \in \{0, 0.5, 1.0\}$, width exponent $\in \{0, -0.5, -1.0\}$), all 9 settings score `78.2%–80.0%` (default $\beta=0.5, N_d^{-1/2}$: `80.0%`, vs. MoE-Spec-B `76.4%`). Across 12 pairs, default $(\beta=0.5, N_d^{-1/2})$ averages `+0.36 pp` above $(\beta=1.0, N_d^0)$.

## 2. Beyond Greedy Benchmark Accuracy

- **Temperature Sampling ($T=1.0$, 3 seeds, Qwen3-Instruct / GSM8K):**
  - `AcceptMoE`: `95.58 ± 0.49%` vs. `Standard SD`: `95.30 ± 0.26%` (`+0.28 ± 0.38 pp`).
- **Open-Ended Instruction Following (IFEval, 541 prompts, strict prompt-level, Qwen3-Instruct):**
  - `AcceptMoE`: `83.18%` (`450/541`) vs. `Standard SD`: `82.99%` (`449/541`; `AcceptMoE` vs. `Standard SD` McNemar `12/11`, `p = 1.000`) vs. `Vanilla AR`: `82.62%` (`447/541`; `Vanilla AR` vs. `Standard SD` McNemar `5/7`, `p = 0.774`).
- **Token-Level Distribution Fidelity (50 prompts at shared prefixes):**
  - Qwen3-Instruct / GSM8K (`3,490` positions): top-1 agreement **`98.8%`**, median KL `1.4e-9`, mean KL `0.0050` (AR vs. SD reference: `99.5%`, mean KL `0.0014`).
  - Qwen3-Coder / HumanEval (`9,548` positions): top-1 agreement **`99.6%`**, median KL `7.1e-11`, mean KL `0.0081` (AR vs. SD reference: `99.8%`, mean KL `0.0012`).

## 3. Generalization Across Cache Capacity ($X$), Tree Size ($N$), and Batch Size

- **Offload Cache Capacity Sweep (RTX 5090, Qwen3-Instruct / HumanEval):**

| GPU Pool Slots ($X$) | Standard SD (tok/s) | AcceptMoE (tok/s) | Speedup | H2D Reduction |
|---:|---:|---:|---:|---:|
| `32` | `9.60` | `34.40` | **`3.58×`** | `-86.6%` |
| `48` (paper setting, sweep rerun) | `20.91` | `46.61` | **`2.23×`** | `-87.4%` |
| `52` | `24.61` | `46.57` | **`1.89×`** | — |

- **Draft Tree Size Sweep (RTX 5090 `X=48` offload speed + H200 shadow accuracy, Qwen3-Instruct / HumanEval):**

| Draft Nodes ($N$) | Standard SD (tok/s) | AcceptMoE (tok/s) | Speedup | H2D Reduction | Accuracy (AcceptMoE vs. SD) |
|---:|---:|---:|---:|---:|---|
| `32` | `29.33` | `43.06` | **`1.47×`** | `-79.5%` | `91.46%` vs. `93.29%` (`p=0.453`) |
| `64` (paper setting, sweep rerun) | `20.92` | `46.80` | **`2.24×`** | `-87.4%` | `90.85%` vs. `93.29%` (`p=0.219`, rerun) |
| `128` | `13.65` | `46.68` | **`3.42×`** | `-92.6%` | `92.07%` vs. `93.29%` (`p=0.727`) |

- **Multi-Batch Scaling (Trace-Based Offline Cost Model, HBM-Resident):**
  - On Qwen3-Instruct / HumanEval, the activated-expert union ratio (`AcceptMoE / natural`) scales as `0.60×` (bs=1), `0.66×` (bs=2), `0.73×` (bs=4), `0.81×` (bs=8), `0.86×` (bs=16), `0.90×` (bs=32).
  - Across 3 pairs, a trace-based cost model calibrated to bs=1 (`1.27–1.35×` measured) estimates `1.19–1.28×` at batch size 4 and `1.09–1.14×` at batch size 8.

## 4. Same-Stack Natural-Routing Offload Accuracy Controls

In a dedicated same-run three-arm control sweep evaluating natural routing (`stock`), AcceptMoE without pruning (`nosub`), and AcceptMoE with pruning (`swapmax`) side by side on the exact same stack:
- **Qwen3 (8 pairs, H200 `X=48` shadow):** `stock 89.66%` → `nosub 89.57%` (`-0.09 pp`) → `swapmax 89.15%` (`-0.42 pp` pruning, **`-0.50 pp` total** from unrounded means; `0/8` pairs significant).
- **GPT-OSS-120B (4 pairs, B6000 `X=48` transport-elided packed):** `stock 93.58%` → `nosub 92.45%` (`-1.13 pp`) → `swapmax 92.04%` (`-0.41 pp` pruning, **`-1.54 pp` total**; HumanEval `94.51% → 89.63%`).

*(Note: Because the persistent LRU cache is sensitive to single-draw tie flips across a split, this separate three-arm control replicate differs slightly from the main paper's Table 1 / `data/reported/accuracy_ablations.json` offload run, which scored `89.29%` on Qwen3 (`-0.28 pp` vs. `nosub`) and `92.18%` on GPT-OSS (`-0.27 pp` vs. `nosub`, `-0.27 pp` overall); see `docs/PROVENANCE.md` for persistent-cache variance notes.)*

## 5. Self-Sizing Rule & Commitment-Weight Alternatives

- **Alternative Sizing Rules (4 pairs, H200 eager EAGLE-3, identical weights & anchor):**
  - `effective_rank` (ours): `|S| = 23.6–31.4`, `77.2%–95.0%` accuracy.
  - `largest_gap`: collapses to `|S| = 6.0–10.3` (`-63.89 pp` mean vs. `effective_rank`, `p < 0.001`).
  - `max_curvature`: collapses to `|S| = 6.3–10.7` (`-58.37 pp` mean vs. `effective_rank`, `p < 0.001`).
- **Draft Weight-Source Ablation (Qwen3-Instruct / MBPP, $B_0=30$):**
  - Offline $\hat{p}_d$: `80.0%`; online draft path probability: `79.4%` (`p=0.648`); node probability: `79.0%` (`p=0.332`); $\hat{p}_d \times \text{path}$: `80.0%` (`p=1.000`); all significantly above MoE-Spec-B (`76.4%`, `p=0.002`).

## 6. Offload & HBM Throughput vs. Accuracy-Qualified MoE-Spec

- **RTX 5090 `X=48` Offload vs. Workload-Tuned MoE-Spec:** Using a per-pair accuracy qualification threshold $L_A = \hat{p}_A - \sqrt{\hat{p}_A(1-\hat{p}_A)/N}$ over $[B_0-16, B_0+16]$, smallest qualifying budgets span `16–50` experts across the 12 pairs (note: `Instruct/GSM8K` `B=42` probe was omitted after environment faults, leaving `B_min=50`; `OSS/GSM8K` qualified at the lowest probed point `B=16`). AcceptMoE achieves **`1.20×`** geometric-mean speedup over `MoE-Spec@B_min` (`0.90–1.84×`; `1.11×` without pruning) and **`1.48×`** over `MoE-Spec@B_max`.
- **HBM-Resident vs. MoE-Spec (B6000):** At matched $B_0$, AcceptMoE / MoE-Spec geometric mean is `1.056×` (primarily reflecting our fused Triton selector vs. MoE-Spec's unfused PyTorch selector, ~`60.5 µs/layer`); at $B_{\min}$, `1.14×` raw (`1.08×` selector-cancelled).
