# FT09 fine-tuning submission (v1)

`finetune/original` is the LoRA adapter trained on Levels 1–5.
`finetune/editor` continues from that adapter on editor levels 101–103.
Each adapter folder contains the LoRA weights and `adapter_config.json`.
The base-model revision is in `settings.json`. The loss curve and `trainer_state.json` sit next to each adapter.

Dataset v2 and the retrained adapters will be submitted later.
