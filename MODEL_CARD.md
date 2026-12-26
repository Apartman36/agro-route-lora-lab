---
license: mit
base_model: Qwen/Qwen3.5-4B
library_name: peft
language:
  - en
  - ru
tags:
  - lora
  - bf16
  - qwen3.5
  - structured-output
  - tool-calling
  - agriculture
  - bilingual
pipeline_tag: text-generation
---

# Qwen3.5-4B Agro Route BF16 LoRA (`ce-sft`)

A lightweight **123.9 MB BF16 LoRA adapter** (`r=16`, `alpha=32`, text-only `all-linear`, `0/496` vision tensors, `32.46M` trainable params = `0.77%`) fine-tuned on **Qwen/Qwen3.5-4B** for strict bilingual (EN/RU) JSON routing, tool selection, missing-data abstention (`ASK_FOR_DATA`), and extractive/rule agricultural reasoning.

Trained in **6.1 minutes** on a single consumer **RTX 5060 Ti 16 GB** (`10.8 GB` peak VRAM).

- **Code, SQLite ledger & full ablation (CE vs DFT):** [Apartman36/agro-route-lora-lab](https://github.com/Apartman36/agro-route-lora-lab)

## Benchmark Summary (Greedy Decoding, `enable_thinking=False`)

| Configuration | Held-out `test_90` | External OOD `holdout_150` | JSON Valid | EN / RU (OOD) |
|---|---:|---:|---:|---:|
| `Qwen3.5-9B` (`Q8_0`, zero-shot) | 45.6% (41/90) | — | 98.9% | — |
| `Qwen3.5-4B` (`bf16`, zero-shot) | 48.9% (44/90) | 50.7% (76/150) | 90.0% | 57.3% / 44.0% |
| `Qwen3.5-4B` + **CE-LoRA** (this adapter, raw) | **84.4%** (76/90) | **72.0%** (108/150) | 100.0% | 73.3% / 70.7% |
| `Qwen3.5-4B` + **CE-LoRA + 2-Step Tool Router** | **100.0%** (90/90) | **99.3%** (149/150) | **100.0%** | **100.0% / 98.7%** |

- **Paired McNemar vs base `bf16`:** `test_90` `lora_only=35, base_only=3, p < 1e-6`; `ood_150` `lora_only=40, base_only=8, p = 3e-6`.
- **CE vs DFT (`arXiv:2508.05629`) ablation:** Replacing CE with `stop_grad(p_t) * CE_t` under identical hyperparameters degraded OOD accuracy to `47.3%` (`missing_data = 0%`) by starving gradients on low-probability schema action tokens.

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen3.5-4B"
adapter_id = "Apartman36/qwen35-4b-agro-route-lora"

tok = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_id)

msgs = [
    {
        "role": "system",
        "content": (
            "You are a strict bilingual (EN/RU) agricultural reasoning assistant. "
            'Respond ONLY with a single valid compact JSON object: {"action": "ANSWER", "answer": "<concise answer>"} '
            'or {"action": "ASK_FOR_DATA"} if required data is missing.'
        ),
    },
    {
        "role": "user",
        "content": "[Category: tool_selection | Lang: en]\nQuestion: Only select the calculator for Vapor Pressure Deficit from temperature and RH.",
    },
]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## License
MIT
