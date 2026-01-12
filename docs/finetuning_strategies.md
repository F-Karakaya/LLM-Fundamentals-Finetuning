# Fine-tuning Strategies

## Full Fine-tuning
* **Mechanism:** Updates all parameters of the model during backpropagation.
* **Pros:** Maximum theoretical performance ceiling.
* **Cons:** Requires massive memory (to store optimizer states for every parameter). For a 7B model, this is prohibitively expensive for consumer hardware.

## LoRA (Low-Rank Adaptation)
* **Mechanism:** Instead of updating the full weight matrix $W$, we freeze $W$ and train two small matrices $A$ and $B$ such that $\Delta W = BA$.
* **Rank ($r$):** The dimension of the inner product. Lower $r$ means fewer parameters.
* **Alpha ($\alpha$):** Scaling factor.
* **Pros:** Reduces trainable parameters by ~99%, drastically lowering VRAM usage. Often achieves comparable performance to full fine-tuning.

## QLoRA (Quantized LoRA)
* **Mechanism:** LoRA + 4-bit quantization of the base model.
* **Pros:** Allows fine-tuning widespread models (like Llama-3-70B) on single GPUs.
* **Tradeoff:** Slightly slower inference/training due to dequantization overhead, but enables massive accessibility.
