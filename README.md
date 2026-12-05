# MILES: Modular Instruction Memory with Learnable Selection for Self-Improving LLM Reasoning
[Ruilin Tong](https://github.com/RuilinTong), [Dong Gong](https://donggong1.github.io/)<sup>*</sup>

[Artificer AI Lab](https://donggong1.github.io/group/), [University of New South Wales (UNSW Sydney)](https://www.unsw.edu.au/)

<sup>*</sup>Corresponding author

[![Project Page](https://img.shields.io/badge/Project-Page-a22799)](https://artificer-ai-lab.github.io/MILES/)
[![arXiv](https://img.shields.io/badge/arXiv-2607.06974-b31b1b)](https://arxiv.org/abs/2607.06974)
[![PDF](https://img.shields.io/badge/PDF-arXiv-555555)](https://arxiv.org/pdf/2607.06974)

Official code for the NeurIPS 2026 paper.

**TL;DR:** MILES lets a frozen LLM improve itself at test time from its own reasoning trajectories, without ground-truth labels. From problems it answers confidently, it extracts sub-goals and the sub-skills (sub-instructions) that achieve them into a modular memory, and it learns online when to read each memory unit, so that later, uncertain problems are solved by composing these sub-skills step by step.

**Project page:** https://artificer-ai-lab.github.io/MILES/

> **Version note.** This repository contains an updated version of MILES. The prompts, the selection-head training and some search settings differ from the version used for the paper, so results obtained with this code can differ from the numbers reported in the paper. The prompts used for the paper's experiments are printed in the paper's appendix.

## Overview
![Overview of MILES](assets/teaser.png)

MILES improves test-time reasoning by constructing memory and learning memory selection from confident samples, then applying the learned memory to guide reasoning on uncertain samples.

MILES keeps a memory of modular units. Each unit pairs a sub-goal embedding with a sub-instruction and has its own learnable selection head. For each question:

1. **Routing.** MILES samples a few rollouts and measures how often they agree on the answer.
2. **Confident questions** (high agreement) are solved with MCTS. Their reasoning steps are clustered and summarised into new memory units, and the steps where a unit was applied become training data for that unit's selection head.
3. **Uncertain questions** (low agreement) are solved with memory-guided tree search. Candidate sub-instructions are retrieved by sub-goal similarity (Layer 1) and re-ranked by the selection heads (Layer 2) before the next reasoning step is generated.

The memory and the selection heads are updated while the benchmark is processed, so no labelled data or model fine-tuning is needed.

## Abstract
Large language models (LLMs) increasingly improve their reasoning at test time via additional computation, yet most existing works treat each problem in isolation. When problems arrive sequentially, accumulating reusable experience across them can further improve performance. Existing memory-based methods either store whole-solution templates that generalize poorly to novel problems or use heuristic step-level selection that is not optimized for final-answer correctness. Learning selection policies requires large-scale training data and fixed action spaces, making such approaches unsuitable for test-time settings where memory expands incrementally and only limited supervision is available.

We propose **MILES** (**M**odular **I**nstruction Memory with **LE**arnable **S**election), a framework that dynamically expands step-wise memory and applies correctness-optimized memory composition under realistic test-time constraints. MILES maintains modular memory units consisting of asymmetric pairs of sub-goal embeddings and sub-instructions, each associated with a learnable selection head. This memory structure enables a coarse-to-fine retrieval mechanism: The coarse level enables memory expansion and collects supervision for training selection heads from confident samples, while the fine stage applies learned selection heads to rerank coarse-level candidates and guide reasoning for uncertain samples. MILES achieves self-improvement by using its own confidence as the learning signal at test time, or given feedback such as labeled data in an offline setting.

MILES consistently matches or outperforms prior methods while achieving superior accuracy–efficiency tradeoffs. Extensive experiments demonstrate its effectiveness, robustness, and transferability.

## Method
![Technical overview of MILES](https://artificer-ai-lab.github.io/MILES/assets/miles_method.svg)

Answer agreement routes each question. On the WRITE path, confident questions grow the memory and train per-unit selection heads from pseudo-labeled MCTS rollouts. On the READ path, uncertain questions compose sub-instructions through coarse-to-fine retrieval inside a memory-guided tree search. The bottom strip shows the selection objective and the per-unit BCE surrogate used to train the heads. An animated walkthrough is on the [project page](https://artificer-ai-lab.github.io/MILES/).

## Setup

**Requirements**
- Python 3.9. The release was tested with Python 3.9.25, PyTorch 2.5.1 and CUDA 12.1; `requirements.txt` pins the package versions from that environment.
- A CUDA GPU. Clustering and selection-head training run on the GPU.
- An OpenAI API key. This release supports `gpt-4.1-mini-2025-04-14` (via LiteLLM) with `text-embedding-3-small` embeddings.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...   # or pass --api_key
```

## Data

Each config's `data_path` points to a folder under `data/`. Run the commands below from the repository root.

| Benchmark | Expected files | How to build |
|---|---|---|
| MATH-500 | `data/MATH-500/test_all.json`: a JSON list of records with `problem` and `solution` fields | export `HuggingFaceH4/MATH-500` (snippet below) |
| AIME 2024 / 2025 | `data/AIME_2024`, `data/AIME_2025`: Hugging Face datasets saved with `save_to_disk`, with fields `input` (problem) and `target` (answer) | copy from Dynamic Cheatsheet (below) |
| GPQA-Diamond | `data/GPQA/GPQA-diamond.pkl` | `python -m dataset.make_gpqa_dataset --out_path data/GPQA` |
| MMLU-Pro Physics / Engineering | `data/MMLU-Pro/subset_physics.pkl`, `data/MMLU-Pro/subset_engineering.pkl` | see below |

**MATH-500**

```python
import json, os
from datasets import load_dataset
os.makedirs("data/MATH-500", exist_ok=True)
ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
json.dump([dict(x) for x in ds], open("data/MATH-500/test_all.json", "w"))
```

**AIME 2024 / 2025.** These are the AIME datasets released with [Dynamic Cheatsheet](https://github.com/suzgunmirac/dynamic-cheatsheet) (MIT License).

```bash
git clone https://github.com/suzgunmirac/dynamic-cheatsheet.git
mkdir -p data
cp -r dynamic-cheatsheet/data/AIME_2024 dynamic-cheatsheet/data/AIME_2025 data/
```

**GPQA-Diamond**
- `Idavidrein/gpqa` is a gated dataset on Hugging Face. Accept its terms on the dataset page, then log in with `hf auth login` (or set `HF_TOKEN`) before running the script.
- The script shuffles the answer options with a fixed seed, so every build gives the same order. This is not the order used in the paper's runs.
- The GPQA authors ask that examples not be posted online in plain text, so no GPQA data is included here.

**MMLU-Pro.** Following Dynamic Cheatsheet, the paper uses 200 randomly sampled questions from each of the Physics and Engineering categories.

```bash
python -m dataset.make_mmlu_pro_dataset --out_path data/MMLU-Pro     # one .pkl per category
python -m dataset.make_subset --target_file data/MMLU-Pro/physics.pkl --num 200
python -m dataset.make_subset --target_file data/MMLU-Pro/engineering.pkl --num 200
```

`make_subset.py` samples with a fixed seed, so every build gives the same subset. This is not the subset used in the paper, so results can differ from the paper's.

## Running

```bash
python main_mcts.py --config_file configs/mcts_aime2024.yaml --local_path runs/aime2024
```

**Arguments**

| Argument | Meaning |
|---|---|
| `--config_file` | One of the six files in `configs/`. |
| `--local_path` | Output folder: search trees, memory and selection heads. Questions already processed in this folder are skipped, so an interrupted run can be resumed. |
| `--n_sample` | Optional. Stop after this many questions have been processed in this run; questions skipped because they were already processed do not count. |
| `--api_key` | Optional. Used instead of `OPENAI_API_KEY`. |
| `--force_update` | `start` rebuilds the memory units and retrains all selection heads from the data in `--local_path`, then exits. `end` does the same after the last question. |
| `--id_bias` | Offset added to question ids in the output folder names. |

**Resuming.** A question's folder (`mcts_<id>` or `infer_<id>`) is created when work on that question starts, so a question that was interrupted counts as processed and is skipped on restart. Before restarting, delete the folder of the question that was running when the run stopped. Otherwise the next memory update stops with a `FileNotFoundError`, because that folder has no saved search tree. The accuracy printed after a restart covers only the questions processed since the restart.

**Output.** Accuracy and token usage are printed after every question and at the end of the run.

## Configuration

Every setting the code reads is listed in each config. Each config has two groups:
- settings that differ between the six benchmarks;
- settings that are the same for all benchmarks.

Within each group, settings are ordered by component: routing, MCTS, memory construction, selection heads, memory-guided tree search, models and decoding. Each line carries a short comment.

Names used in the paper:

| Paper | Config |
|---|---|
| routing rollouts | `check_rollouts` |
| answer-consistency threshold | `min_ans_prop` |
| MCTS rollouts / depth / children nodes | `num_rollout` / `max_depth` / `max_children` |
| exploration constant C | `exp_weight` |
| α_sum | `act_alpha` |
| α_eff | `eff_range` |
| minimum cluster size | `min_act_size` |
| classifiers per sub-instruction | `cond_models` |
| hidden units of the selection head | `hidden_dim` |
| selection-head update interval (questions) | `train_interval` |
| context prototypes (fraction of application cases) | `max_key` |
| memory-guided tree search stages / rollouts per stage | `inf_max_depth` / `depth_exp` |
| β_c2f | `1 - inf_alpha_v` |

## Repository structure

| Path | Contents |
|---|---|
| `main_mcts.py` | Entry point: routing, MCTS, memory-guided tree search and memory updates. |
| `mcts/` | MCTS for confident questions. |
| `infer_ts/` | Memory-guided tree search for uncertain questions. |
| `memory/` | Memory units, selection heads (`condition_model.py`) and training data. |
| `dynamic_actions/` | Clustering steps and summarising sub-instructions. |
| `generator/`, `models/` | LLM and embedding calls. |
| `dataset/` | Data loaders, answer checking and data-preparation scripts. |
| `prompts/`, `prompts_choice/` | Prompts for math and multiple-choice benchmarks. |
| `configs/` | One config per benchmark. |

## Acknowledgements

This repository includes code adapted from other projects:
- `mcts/monte_carlo_tree_search.py` starts from Luke Harold Miles' minimal MCTS implementation (public domain).
- `dataset/parser.py` is adapted from the [Qwen2.5-Math](https://github.com/QwenLM/Qwen2.5-Math) evaluation code (MIT License).
- `prm800k_grading/` is the grading code of [openai/prm800k](https://github.com/openai/prm800k) (MIT License).

The AIME data comes from [Dynamic Cheatsheet](https://github.com/suzgunmirac/dynamic-cheatsheet) (MIT License).

## License

This code is released under the MIT License (see [LICENSE](LICENSE)). Bundled third-party code keeps its own copyright and licence; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@inproceedings{tong2026miles,
  title     = {MILES: Modular Instruction Memory with Learnable Selection for Self-Improving LLM Reasoning},
  author    = {Tong, Ruilin and Gong, Dong},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Key results

All numbers in this section are from the paper. They were obtained with the version of the code and the prompts used for the paper, so results from this release can differ (see the version note above). Accuracies are final-answer accuracy (%); unless stated otherwise they are means over several runs, and the paper gives their 95% confidence intervals.

**Accuracy on six benchmarks with GPT-4.1-mini**

| Benchmark | Zero-shot CoT | Self-consistency | Best memory baseline | MILES |
|---|---|---|---|---|
| MATH-500 | 87.33 | 89.20 | 87.47 (BoT) | **92.27** |
| AIME 2024 | 48.67 | 59.67 | 62.33 (DC) | **66.36** |
| AIME 2025 | 44.67 | 53.67 | 59.33 (DC) | **60.33** |
| GPQA-Diamond | 70.71 | 72.02 | 67.34 (AM) | **73.06** |
| MMLU-Pro Physics | 82.33 | 83.00 | 83.67 (BoT) | **84.83** |
| MMLU-Pro Engineering | 67.67 | 72.33 | 71.50 (BoT) | **75.17** |

The memory baselines are Buffer-of-Thoughts (BoT), Dynamic Cheatsheet (DC), ArcMemo (AM) and ReasoningBank (RB).

- **MILES is the most accurate method on all six benchmarks with GPT-4.1-mini.** It improves on self-consistency by 1.0 to 6.7 points, most on the two AIME benchmarks.
- **The result holds across backbones.** Over four backbones (GPT-4.1-mini, GPT-4.1, Qwen3-30B-Instruct and GPT-OSS-20B), MILES is the best or tied-best method in 21 of 22 benchmark–backbone pairs. The exception is AIME 2025 with GPT-4.1, where Dynamic Cheatsheet scores higher (47.33 against 42.67). On the two open-weight backbones, MILES matches or exceeds self-consistency everywhere, while the sample-level memory baselines (BoT and DC) often fall below zero-shot CoT.

**Accuracy at the same compute** (GPT-4.1-mini, comparable output-token budgets, single run)
- On AIME 2024, MILES reaches 66.67% with 3.99M output tokens; the best memory baseline reaches 63.33% (DC with code, 4.10M).
- On AIME 2025, MILES ties DC with code at 60.00% while using 3.61M output tokens instead of 4.61M.
- MILES is also the most accurate method on GPQA-Diamond (73.23%), MMLU-Pro Physics (85.00%) and MMLU-Pro Engineering (75.00%) at comparable budgets.
- So the gains mainly reflect how the memory is built and selected, rather than extra computation.

**Both selection layers matter** (GPT-4.1-mini)

| Memory selection | AIME 2024 | AIME 2025 |
|---|---|---|
| Neither layer (no memory) | 59.33 | 53.33 |
| Layer 1 only (sub-goal similarity) | 62.66 | 55.33 |
| Layer 2 only (selection heads) | 64.00 | 58.00 |
| Both layers (MILES) | **66.36** | **60.33** |

- Learned selection heads add accuracy beyond sub-goal similarity. Replacing them with LLM re-ranking (64.67 and 56.67) or with similarity to earlier successful states (64.00 and 56.00) also does worse.
- Under matched reasoning states, reasoning paths that apply a selected sub-instruction are more accurate than paths without one on all six benchmarks: by 0.6 to 10.8 points with GPT-4.1-mini, and by 2.2 to 8.7 points with GPT-4.1.

**The memory transfers**
- **Across models:** with GPT-4.1-mini as the reasoning backbone, memory built from Qwen3-30B-Instruct's rollouts raises accuracy from 59.33 (no auxiliary model) to 68.00 on AIME 2024, and from 53.33 to 60.00 on AIME 2025.
- **From labelled data:** memory can also be built in advance from labelled problems of the same domain: AIME 2020–2024 for AIME 2025, and the non-Diamond GPQA questions for GPQA-Diamond. On the most uncertain test questions it raises accuracy as follows (memory built by Qwen3-30B-Instruct / by GPT-4.1-mini):
  - AIME 2025, 13 questions: from 18.46 to 28.46 / 36.92;
  - GPQA-Diamond, 31 questions: from 45.97 to 56.77 / 54.19.

## Appendix: hyperparameter tuning notes

The settings used for each benchmark are in `configs/`. This appendix explains what the main settings control and which way to move them when adapting MILES to a new model or benchmark. Trends attributed to the paper's ablations were measured with the version of the code used for the paper.

### Settings to adjust first

**Routing** (`min_ans_prop`, `check_rollouts`, `check_interval`)
- `min_ans_prop` is the share of routing rollouts that must agree on the majority answer for a question to count as confident.
  - Confident questions are solved with MCTS and add to the memory. Uncertain ones are solved with memory-guided tree search and use the memory.
  - Raising it sends more questions to memory-guided tree search, so the memory grows more slowly.
  - Its best value depends on how often the model is right on the task, so it differs between models and benchmarks. Lower it for tasks the model finds hard.
- `check_rollouts` sets how many rollouts are sampled before the first agreement check.
- Agreement is checked again during MCTS, at the points set by `check_interval`. A question can therefore still move to memory-guided tree search partway through.

**MCTS budget** (`num_rollout`, `max_depth`, `root_children`, `expand_root`)
- More rollouts per confident question give more trajectories to summarise and more training data for the selection heads.
- In the paper's ablation, more rollouts produced more memory units and higher accuracy.
- Harder benchmarks need a larger budget. The AIME configs also use deeper trees.
- The first `root_children` rollouts are responses generated directly from the question, `num_zero_shot` of them without a sub-instruction. In the provided configs both equal `check_rollouts`, so these are the responses the first agreement check sees. They count towards `num_rollout`. MCTS then continues from `expand_root` of them, chosen at random; the others still count for the agreement and the majority vote. Reducing `expand_root` can make MCTS more efficient, because the remaining rollouts concentrate on fewer branches.

**How general memory units are** (`min_act_size`, `act_alpha`)
- `min_act_size` is the smallest cluster of steps that is summarised into a memory unit.
  - Small clusters give overly specific sub-instructions, and large clusters give overly generic ones.
  - The paper's ablation found a middle range stable.
  - It also sets how many clusters k-means forms. While fewer than `min_ood_act` × `min_samples` unmatched steps (steps without a sub-instruction) have been collected, k-means forms one cluster per `min_act_size` steps. A cluster becomes a memory unit only if it also has at least `min_samples` samples, and fewer, larger clusters reach that more often. So a larger value can create more memory units, not fewer. With this code on AIME 2024, raising it from 10 to 20 gave 22 memory units instead of 15, and accuracy did not change measurably (20/30 against 19/30, one run each).
- `act_alpha` (α_sum) weights step-goal similarity when clustering. Keep it above zero: ignoring step-goal similarity lowered accuracy in the paper's ablation.

**How widely a unit is applied** (`eff_range`, α_eff)
- This scales how far a step-goal may be from a unit's sub-goal for the unit to still be applied.
  - If the range is too narrow, few units are applied.
  - If it is too wide, units are applied to steps they do not fit.
- Use a narrower range when sub-instructions transfer less between questions, as on the multiple-choice benchmarks.
- A narrower range also has indirect effects. It leaves more steps without a sub-instruction, and these unmatched steps are what new memory units are summarised from, so more memory units are created. With this code on AIME 2024, lowering it from 2.0 to 1.0 cut the MCTS steps that used a sub-instruction from 53% to 14%, but gave 32 memory units instead of 15, and memory-guided tree search kept a memory unit at 45% of the positions it evaluated instead of 12%. Accuracy did not change measurably (19/30 against 19/30, one run each).

**Similarity versus selection heads** (`inf_alpha_v`, which equals 1 − β_c2f)
- This is the weight of sub-goal similarity, relative to the selection heads, when memory-guided tree search ranks candidate sub-instructions. Lower values trust the selection heads more.
- The math configs rely on the selection heads alone. The multiple-choice configs give similarity more weight.
- Both layers matter: in the paper's ablation, removing either one lowered accuracy.

**Memory-guided tree search** (`inf_max_depth`, `depth_exp`, `num_objs`, `obj_act_num`, `min_conf`, `inf_cond_prob`, `min_cond_conf`)
- **Budget.** `inf_max_depth` (stages) and `depth_exp` (rollouts per stage) set the search budget for each uncertain question. The provided configs all use 5 stages of 4 rollouts.
- **Candidate pool.** At each position, the candidates that the selection heads re-rank come from `num_objs` step-goals, with `obj_act_num` retrieved units for each. A larger pool gives the selection heads more to choose from, but costs more step-goal calls.
- **Filtering.** A candidate is kept only if both of these hold:
  - its selection head predicts success rather than failure;
  - its confidence is at least `min_conf`.

  The remaining slots become steps without a sub-instruction. Raising `min_conf` makes the search fall back to such steps more often.
- **When Layer 1 finds nothing.** If Layer 1 finds no unit for a step-goal, the selection heads may still propose one. They do so with probability `inf_cond_prob`, and only if the unit's confidence is at least `min_cond_conf`.

**Selection heads** (`train_interval`, `min_samples`, `cond_models`, `hidden_dim`, `n_layer`, `min_acc`)
- `train_interval` and `min_samples` set how often heads are retrained.
  - Retraining more often costs more GPU time.
  - The AIME configs, the smallest benchmarks, retrain after every question.
- If a head stays below its target accuracy `min_acc`, training tries again with a larger hidden size, starting from `hidden_dim`, and different dropout. A lower `min_acc` therefore ends this search sooner.
- The memory-construction and memory-application settings also change the heads' training data. With this code on AIME 2024, `min_act_size` 20 or `eff_range` 1.0 (instead of 10 and 2.0) left far fewer trainings needing the largest hidden size (9% and 0.4%, against 51%), and the filter in memory-guided tree search kept more candidates.

### Settings that are the same for all benchmarks

These are listed under "same for all benchmarks" in every config. Start from them.

### How the math and multiple-choice configs differ

Compared with the math configs, the multiple-choice configs:
- give sub-goal similarity more weight (`inf_alpha_v`);
- use a smaller selection head (`n_layer`) with a lower target accuracy (`min_acc`);
- filter candidates more strictly (`min_conf`).

They also apply memory units more narrowly than the AIME configs (`eff_range`).

### Diagnosing errors

With `verbose: true`, the run prints the search as it goes. Memory-guided tree search also writes a `selection_data_*.pkl` file to each question's `infer_*` folder for every position it evaluates. The file holds the step-goals, and the candidate sub-instructions with their similarities and selection-head scores. It is written after filtering, so it holds only the candidates that passed: a slot whose candidate was filtered out looks the same as one for which no unit was found, a `-1` (a step without a sub-instruction). The log shows how much the filter removes. The `prune branches` line, printed when memory-guided tree search starts, counts the question's MCTS branches with a memory unit that were removed. The `zero shot step proportion` lines (printed when `balance_expand` is `'balance'`) show how often the search has used steps without a sub-instruction.

Check the stages in order:

| What you see | Stage | Settings to look at |
|---|---|---|
| Step-goals are vague or miss the point of the next step | Step-goal generation | The step-goal prompt, `obj_temp`, `inf_obj_temp` |
| A fitting unit exists but a worse one is chosen | Two-layer selection | `inf_alpha_v`, `min_conf`, `num_objs`, `obj_act_num` |
| No fitting unit exists | Memory coverage | `num_rollout`, `min_act_size`, `act_alpha`, `eff_range`; or fall back to steps without a sub-instruction more often (`min_conf`, `inf_cond_prob`, `min_cond_conf`) |
| A fitting sub-instruction is applied but the final answer is wrong | Rollouts and answer checking | `max_tokens`, `inf_max_depth`, `depth_exp` |

### Cost

**API calls grow with:**
- `check_rollouts`, for every question;
- `num_rollout` and `max_depth`, for confident questions;
- `inf_max_depth`, `depth_exp` and `num_objs`, for uncertain questions.

`max_tokens` caps the length of each response.

**GPU time grows with:**
- `cond_models` and `train_steps`, for each retraining;
- how often retraining happens (`train_interval`, `min_samples`).
