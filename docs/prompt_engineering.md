# Prompt Engineering

## Why it works
LLMs are "few-shot learners" (Brown et al., 2020). They can identify patterns in the context window and continue them. By structuring the prompt effectively, we guide the model's probability distribution towards the desired output format.

## Techniques
### Zero-shot
Asking the model to perform a task without examples.
> "Translate this to French: Hello."

### Few-shot (In-Context Learning)
Providing examples of inputs and desired outputs.
> "English: Hello -> French: Bonjour"
> "English: Good bye -> French: Au revoir"
> "English: Cat -> French:"

### Chain-of-Thought
Encouraging the model to "think" step-by-step.
> "Let's think step by step..."

## Limitations
* **Sensitivity:** Small changes in wording ("Please explain" vs "Explain") can yield drastically different results.
* **Hallucination:** A perfect prompt does not guarantee factual correctness if the knowledge isn't in the model weights.
* **Context Window:** There is `a limit to how many examples you can provide.
