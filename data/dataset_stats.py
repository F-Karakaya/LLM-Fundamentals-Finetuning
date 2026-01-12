import json
import matplotlib.pyplot as plt
import os
from transformers import AutoTokenizer

# Configuration
DATA_PATH = "data/raw/domain_texts.jsonl"
OUTPUT_PLOT = "outputs/plots/token_distribution.png"
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

def compute_stats():
    print(f"Loading data from {DATA_PATH}...")
    if not os.path.exists(DATA_PATH):
        print("Data file not found!")
        return

    lengths = []
    
    # We use a standard tokenizer to estimate length
    print(f"Loading tokenizer {MODEL_NAME}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        # Fallback to simple split if tokenizer fails (e.g. offline)
        tokenizer = None

    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            # Combine instruction and response to measure total sequence length
            text = item.get("instruction", "") + " " + item.get("response", "")
            
            if tokenizer:
                tokens = tokenizer.encode(text)
                lengths.append(len(tokens))
            else:
                # Rough approximation if tokenizer fails
                lengths.append(len(text.split()))

    print(f"Computed stats for {len(lengths)} examples.")
    print(f"Max length: {max(lengths)}")
    print(f"Avg length: {sum(lengths)/len(lengths):.2f}")

    # Plotting
    plt.figure(figsize=(10, 6))
    plt.hist(lengths, bins=20, color='skyblue', edgecolor='black')
    plt.title("Token Length Distribution")
    plt.xlabel("Number of Tokens")
    plt.ylabel("Frequency")
    plt.grid(axis='y', alpha=0.75)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_PLOT), exist_ok=True)
    
    plt.savefig(OUTPUT_PLOT)
    print(f"Plot saved to {OUTPUT_PLOT}")

if __name__ == "__main__":
    compute_stats()
