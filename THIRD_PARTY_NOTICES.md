# Third-Party Notices and Attribution

This repository is released under the Apache License, Version 2.0 (see [LICENSE](LICENSE)).
The following third-party software, evaluation datasets, and templates are either
interoperated with or partially redistributed under their own licenses, which continue
to govern those materials.

## 1. Software Interoperability (Not Redistributed)

This repository interoperates with — and does **not** redistribute — SGLang
(Apache-2.0), PyTorch (BSD-3-Clause), Triton (MIT), FlashInfer (Apache-2.0),
HuggingFace Transformers (Apache-2.0), `openai-harmony` (Apache-2.0),
`lm-evaluation-harness` (MIT), or any target/draft model checkpoint weights.
Install those components separately under their respective licenses and terms.

The SGLang source-native patcher (`patches/SGLang/source_native/apply.sh`)
installs minimal integration hooks into a local `sglang==0.5.12.post1`
installation in place; use it inside a dedicated virtual environment.

## 2. Redistributed / Modified Third-Party Materials

### OpenAI `gpt-oss` Harmony Chat Template (Apache-2.0, Modified)
- **File:** `data/protocol/gptoss_harmony_template_20260724.jinja`
- **Upstream source:** OpenAI `gpt-oss-120b` tokenizer chat template
  (`https://huggingface.co/openai/gpt-oss-120b`), licensed under the Apache License,
  Version 2.0 (`https://www.apache.org/licenses/LICENSE-2.0`).
- **Modifications:** Pinned the template snapshot (`Current date: 2026-07-24`) so
  prompt formatting remains byte-identical across offline evaluations and
  reproductions.

### Evaluation Prompt Snapshots & Few-Shot Exemplars
- **Files:** `data/prompts/qwen_speed_prompts.json`,
  `data/prompts/gptoss_speed_prompts.json`, and few-shot exemplars / task
  configurations under `scripts/engine_sglang/harmony_tasks/`
- **Upstream datasets & licenses:**
  - **GSM8K** (Cobbe et al., OpenAI) — MIT License
    (`https://github.com/openai/grade-school-math/blob/master/LICENSE`).
  - **HumanEval** (Chen et al., OpenAI) — MIT License
    (`https://github.com/openai/human-eval/blob/master/LICENSE`).
  - **MATH / MATH-500** (Hendrycks et al.; Lightman et al., OpenAI) — MIT License
    (`https://github.com/hendrycks/math/blob/main/LICENSE`,
    `https://github.com/openai/prm800k/blob/main/LICENSE`).
  - **MBPP** (Austin et al., Google Research) — Creative Commons Attribution 4.0
    International (CC-BY-4.0,
    `https://creativecommons.org/licenses/by/4.0/`),
    `https://github.com/google-research/google-research/tree/master/mbpp`.
- **Modifications:** Deterministic subsets (51 prompts per task) were formatted
  with the target model chat/Harmony templates and hash-pinned for reproducible
  fixed-token throughput benchmarking; task YAML configurations in
  `scripts/engine_sglang/harmony_tasks/` are adapted from EleutherAI
  `lm-evaluation-harness` (`v0.4.12`, MIT License,
  `https://github.com/EleutherAI/lm-evaluation-harness/blob/main/LICENSE`) to
  route code execution through the local `bubblewrap` sandbox and apply canonical
  Harmony final-channel extraction.
