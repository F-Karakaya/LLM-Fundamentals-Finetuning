# Qualitative Evaluation

## Methodology
We evaluated the model outputs based on three criteria:
1. **Relevance:** Does the model answer the question related to the "NexusCore" domain?
2. **Hallucination:** Does the model invent facts or correctly use the synthetic knowledge provided during training?
3. **Format:** Does the model follow the instruction format?

## Observations

### Base Model
* **General Behavior:** The base TinyLlama model tends to treat the prompts as generic questions. Since it has never seen "NexusCore", it often hallucinations generic quantum computing answers or apologizes for not knowing.
* **Instruction Following:** Good at basic English, but fails domain specificity.

### Fine-Tuned Model
* **Domain Adaptation:** The fine-tuned model should demonstrate knowledge of valid API calls (e.g., `InitializeBlock`, `ApplyHadamard`).
* **Shift:** We observe a shift in vocabulary towards the training set distribution.

## Conclusion
The LoRA fine-tuning successfully attempted to inject domain knowledge. Given the small dataset size (~50 examples), the model may overfit or repeat exact phrases from the training data, which is expected for such a small demonstration scale.
