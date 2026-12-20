# FT09 fine-tuning submission (v1)

`finetune/original` is the LoRA adapter trained on Levels 1–5.
`finetune/editor` continues from that adapter on editor levels 101–103.
Each adapter folder contains the LoRA weights and `adapter_config.json`.
The base-model revision is in `settings.json`. The loss curve and `trainer_state.json` sit next to each adapter.

The v1 training files are in `dataset/`, which is the path `training_data.py` reads. Run `notebooks/04_finetuning.ipynb` from this folder.

Dataset v2 and the retrained adapters will be submitted later.
