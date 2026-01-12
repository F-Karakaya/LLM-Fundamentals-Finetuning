# LLM Fine-Tuning & Analysis Repository

## 🚀 Project Overview
This repository demonstrates an end-to-end workflow for working with Large Language Models (LLMs), specifically focusing on **Instruction Tuning** using **LoRA (Low-Rank Adaptation)**.

The project goes beyond simple API calls by implementing a complete pipeline:
1.  **Synthetic Data Generation:** Creating a domain-specific dataset ("NexusCore API") to test knowledge injection.
2.  **Fine-Tuning:** adapting a base model (`TinyLlama-1.1B`) to a new domain using PEFT/LoRA.
3.  **Inference & Comparison:** Systematically comparing responses before and after training.
4.  **Evaluation:** Analyzing loss curves, token distributions, and qualitative improvements.

## 🎯 Objective
To provide a clear, instructional, and runnable reference for:
*   Pre-processing raw text into instruction-tuned datasets.
*   Configuring and running simplified LoRA fine-tuning.
*   Evaluating model performance through quantitative metrics and qualitative inspection.
*   Understanding the impact of prompt engineering.

## 🛠️ Technology Stack
*   **HuggingFace Transformers:** For model loading and inference.
*   **PEFT (Parameter-Efficient Fine-Tuning):** For LoRA implementation.
*   **Datasets:** For efficient data handling.
*   **PyTorch:** Core deep learning framework.
*   **Matplotlib:** For visualizing data statistics and training loss.

## 📂 Repository Structure

| File/Folder | Description |
| :--- | :--- |
| `data/raw/` | Contains raw synthetic domain data. |
| `data/processed/` | Contains formatted training and validation splits. |
| `data/dataset_stats.py` | Script to visualize token length distribution. |
| `models/` | Stores LoRA configuration and base model info. |
| `training/` | Scripts and logs for the fine-tuning process. |
| `inference/` | Scripts to run generation on base and tuned models. |
| `evaluation/` | Metrics calculation and qualitative reports. |
| `outputs/` | **Generated Results:** Plots, logs, and sample text files. |
| `docs/` | Conceptual documentation on LLMs and Fine-tuning. |
| `prompts/` | Zero-shot and few-shot prompt templates. |

## ⚙️ Installation & Usage

1.  **Install Dependencies:**
    ```bash
    pip install transformers datasets peft accelerate matplotlib scipy scikit-learn torch
    ```

2.  **Prepare Data:**
    ```bash
    python data/dataset_stats.py        # Generate token distribution plot
    python data/processed/process_data.py # Create train/val splits
    ```

3.  **Run Fine-Tuning:**
    ```bash
    python training/finetune_lora.py
    ```
    *This generates the adapter weights in `outputs/checkpoints`.*

4.  **Run Inference:**
    ```bash
    python inference/inference_base.py      # Generate baseline answers
    python inference/inference_finetuned.py # Generate tuned answers
    ```

5.  **Analyze Results:**
    ```bash
    python outputs/plot_loss.py             # Plot training loss
    python evaluation/generate_comparison.py # Create comparison Markdown
    ```

## 📊 Results & Analysis

### 1. Training Loss
The loss curve demonstrates the model's convergence on the new dataset.
![Loss Curve](outputs/plots/loss_curve.png)

### 2. Dataset Distribution
Understanding token length is crucial for setting context windows.
![Token Distribution](outputs/plots/token_distribution.png)

### 3. Model Comparison
Below is a sample comparison (generated in `prompts/prompt_comparison.md`) showing how fine-tuning alters behavior:

**Prompt:** "How do I reset a qubit state using NexusCore?"

*   **Base Model:** Likely provides a generic explanation of qubits or admits ignorance.
*   **Fine-Tuned Model:** expected to reference the specific `QubitReset` method from our synthetic training data.

*(See full comparison in `prompts/prompt_comparison.md`)*

## 🧠 Conceptual Concepts

*   **[LLM Fundamentals](docs/llm_fundamentals.md):** Tokenization, Attention, and Architecture.
*   **[Fine-Tuning Strategies](docs/finetuning_strategies.md):** LoRA vs Full Fine-Tuning.
*   **[Prompt Engineering](docs/prompt_engineering.md):** Zero-shot vs Few-shot techniques.

## 👤 Author

Furkan Karakaya
AI & Computer Vision Engineer

📧 [se.furkankarakaya@gmail.com](mailto:se.furkankarakaya@gmail.com)

## ⭐ If this project helps your workflow or research, consider starring the repository.
