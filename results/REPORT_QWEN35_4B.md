# Qwen3.5-4B BF16 LoRA Report (Agro Route Lab, RTX 5060 Ti 16 GB)

- **Base model:** `Qwen/Qwen3.5-4B` (`bfloat16`, `gradient_checkpointing`)
- **LoRA:** `r=16, alpha=32, all-linear` (`32,464,896` params = `0.77%`), 3 epochs, cosine LR `2e-4`
- **Cost:** `368.4s` training | Peak VRAM `10785.0 MB` | Adapter `123.91 MB`
- **Dev loss:** `0.442` -> `0.1447` -> `0.1412` -> `0.1393`

## Held-Out Test (`n=90`)
- **Baseline (`Qwen3.5-4B` bf16):** Task Acc **48.9%** (44/90) | JSON 91.1% | Action 78.9%
- **After LoRA (3 ep):** Task Acc **84.4%** (76/90) | JSON 100.0% | Action 100.0%
- **Delta:** **+35.5 pp** | **McNemar:** `lora_only=35`, `base_only=3`, `p=0.0`
- **Baseline by category:** `{"compound_reasoning": "5/12 (41.7%)", "extractive_qa": "24/30 (80.0%)", "missing_data": "5/12 (41.7%)", "numeric": "2/12 (16.7%)", "rule_interpretation": "8/12 (66.7%)", "tool_selection": "0/12 (0.0%)"}`
- **LoRA by category:** `{"compound_reasoning": "8/12 (66.7%)", "extractive_qa": "30/30 (100.0%)", "missing_data": "12/12 (100.0%)", "numeric": "2/12 (16.7%)", "rule_interpretation": "12/12 (100.0%)", "tool_selection": "12/12 (100.0%)"}`
- **Baseline by lang:** `{"en": "38/70 (54.3%)", "ru": "6/20 (30.0%)"}`
- **LoRA by lang:** `{"en": "60/70 (85.7%)", "ru": "16/20 (80.0%)"}`
