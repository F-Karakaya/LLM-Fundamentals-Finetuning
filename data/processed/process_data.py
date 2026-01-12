import json
import random
import os

RAW_DATA_PATH = "data/raw/domain_texts.jsonl"
PROCESSED_DATA_PATH = "data/processed/train_val_split.jsonl"
VAL_RATIO = 0.1
SEED = 42

def process_data():
    print(f"Reading from {RAW_DATA_PATH}...")
    if not os.path.exists(RAW_DATA_PATH):
        print(f"Error: {RAW_DATA_PATH} does not exist.")
        return

    data = []
    with open(RAW_DATA_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    print(f"Total examples: {len(data)}")
    
    # Shuffle
    random.seed(SEED)
    random.shuffle(data)
    
    # Split
    val_size = max(1, int(len(data) * VAL_RATIO))
    train_size = len(data) - val_size
    
    train_data = data[:train_size]
    val_data = data[train_size:]
    
    print(f"Train size: {train_size}")
    print(f"Val size: {val_size}")
    
    # Add split field and format
    # We will format it as: {"instruction": ..., "response": ..., "split": "train"/"val"}
    # This single file contains both, as requested.
    
    with open(PROCESSED_DATA_PATH, 'w', encoding='utf-8') as f:
        for item in train_data:
            item['split'] = 'train'
            f.write(json.dumps(item) + "\n")
        for item in val_data:
            item['split'] = 'val'
            f.write(json.dumps(item) + "\n")
            
    print(f"Saved processed data to {PROCESSED_DATA_PATH}")

if __name__ == "__main__":
    process_data()
