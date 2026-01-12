# Base Model Information

**Model Name:** `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

## Architecture Details
* **Parameters:** ~1.1 Billion
* **Architecture:** Decoder-only Transformer (Llama 2 architecture)
* **Context Length:** 2048 tokens
* **Hidden Size:** 2048
* **Layers:** 22
* **Heads:** 32

## Why this model?
TinyLlama is a compact, open-source small language model (SLM) pre-trained on ~3 trillion tokens. Its small size (1.1B) makes it feasible to run and fine-tune on consumer hardware (even CPUs or low-VRAM GPUs) while still exhibiting coherent text generation capabilities similar to larger Llama models.

## Usage in this Project
We use this model as the base for Instruction Tuning using LoRA. We inject low-rank adapters into the Query and Value projection matrices of the attention mechanism.
