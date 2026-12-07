# ARC AGI 3 FT09

Multimodal AI course project: collect reasoning traces for FT09, evaluate a VLM, then compare its performance after fine-tuning.

## Notebooks

| Notebook | Use |
| --- | --- |
| [01 Prompt experiments](notebooks/01_prompt_experiments.ipynb) | Try prompts through the LISA API or another compatible API. |
| [02 Data collection](notebooks/02_data_collection.ipynb) | Record attempts, merge the training data and export the dataset ZIP. |
| [03 Baseline evaluation](notebooks/03_baseline_evaluation.ipynb) | Run and inspect the local Qwen baseline on the university GPU cluster. |
| [04 Fine-tuning](notebooks/04_finetuning.ipynb) | Fine-tune the baseline model with LoRA. |
| [05 Editor levels](notebooks/05_editor_levels.ipynb) | Create and test editor puzzles, then record their attempts. |

Dependencies are installed in the notebook cells. See [notebook instructions](notebooks/README.md) for running and resuming attempts.

## Data and results

- [dataset/](dataset/README.md): collected attempts, the merged training dataset and collection notes.
- [eval/](eval/Levels_1-5_Baseline_Evaluation.md): combined baseline results, detailed reports and original run folders with their configurations.
- `finetune/`: trained LoRA adapters with their settings and loss logs.
- `environment_files/`: the versioned offline FT09 game used for collection and evaluation.

## Project notes and code

[Game rules](docs/RULES.md) and [prompt experiments](docs/PROMPT_EXPERIMENTS.md) are in `docs/`.

Shared functions remain in the project root: `ft09_shared.py` handles the game and recording, `ft09_models.py` connects the models, `data_pipeline.py` handles Parquet records, and `training_data.py` converts those records into fine-tuning conversations.

The [original notebook](notebooks/archive/Exploring_ARC_AGI_SDK_FT09.ipynb) is archived with its earlier code and saved outputs. Use the task notebooks above for new work.
