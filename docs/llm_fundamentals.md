# LLM Fundamentals

## Tokenization
Tokenization is the process of converting raw text into a sequence of integers (tokens) that the model can process. Unlike character-level encoding, tokens often represent sub-words, allowing the model to handle rare words and maintain a manageable vocabulary size.
* **Example:** "Fine-tuning" -> ["Fine", "-", "tun", "ing"]
* **Impact:** Affects context window efficiency and language understanding.

## Transformer Architecture
Most modern LLMs utilize the Transformer architecture (Vaswani et al., 2017), specifically the **Decoder-only** variant (like GPT and Llama).
* **Self-Attention:** The core mechanism that allows the model to weigh the importance of different words in a sentence relative to each other, regardless of distance.
* **Feed-Forward Networks:** Process the information gathered by attention.
* **Layer Normalization:** Stabilizes training.

## Pre-training vs. Fine-tuning
* **Pre-training:** The model learns to predict the next token on a massive corpus (trillions of tokens). It learns grammar, facts, and reasoning abilities but not necessarily how to follow instructions.
* **Fine-tuning:** Adjusting the pre-trained parameters on a smaller, specific dataset to align the model's behavior with a specific task (e.g., following instructions, coding, medical diagnosis).
