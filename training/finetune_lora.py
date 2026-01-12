import os
import json
import yaml
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from datasets import load_dataset

# Configuration Paths
LORA_CONFIG_PATH = "models/lora_config.json"
TRAINING_ARGS_PATH = "training/training_args.yaml"
DATA_PATH = "data/processed/train_val_split.jsonl"
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

def load_yaml(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def format_instruction(sample):
    """
    Formats the sample into a prompt suitable for instruction tuning.
    TinyLlama Chat uses ChatML or similar, but we'll use a standard Alpaca-style request or just Q/A
    User: {instruction}
    Assistant: {response}
    """
    return f"User: {sample['instruction']}\nAssistant: {sample['response']}"

def main():
    print("=== Starting LoRA Fine-Tuning ===")
    
    # 1. Load Configurations
    print(f"Loading configurations from {TRAINING_ARGS_PATH} and {LORA_CONFIG_PATH}...")
    train_args_dict = load_yaml(TRAINING_ARGS_PATH)
    lora_config_dict = load_json(LORA_CONFIG_PATH)

    # 2. Load Tokenizer
    print(f"Loading tokenizer for {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token # Llama/TinyLlama usually doesn't have pad token, set to eos

    # 3. Load Dataset
    print(f"Loading dataset from {DATA_PATH}...")
    # helper to filter by split
    dataset = load_dataset('json', data_files=DATA_PATH, split='train') 
    # The file has a 'split' column. We need to filter it.
    # Note: load_dataset with 'json' loads everything into 'train' split by default even if we specify split='train' as arg to load_dataset (it just means returned object is a Dataset, not DatasetDict)
    # Actually, we should load it as a DatasetDict manually or filter.
    
    full_dataset = load_dataset("json", data_files=DATA_PATH)["train"]
    train_dataset = full_dataset.filter(lambda x: x['split'] == 'train')
    val_dataset = full_dataset.filter(lambda x: x['split'] == 'val')
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    def preprocess_function(examples):
        inputs = [format_instruction({"instruction": i, "response": r}) for i, r in zip(examples["instruction"], examples["response"])]
        model_inputs = tokenizer(inputs, max_length=512, truncation=True, padding="max_length")
        
        # For Causal LM, labels are same as input_ids.
        # We want to ignore padding in loss calculation (label = -100)
        labels = model_inputs["input_ids"].copy()
        
        # Mask padding in labels
        # Pad token id is usually 0 or 2 depending on model
        pad_id = tokenizer.pad_token_id
        
        new_labels = []
        for seq in labels:
            new_seq = [l if l != pad_id else -100 for l in seq]
            new_labels.append(new_seq)
            
        model_inputs["labels"] = new_labels
        return model_inputs

    print("Tokenizing dataset...")
    tokenized_train = train_dataset.map(preprocess_function, batched=True)
    tokenized_val = val_dataset.map(preprocess_function, batched=True)

    # 4. Load Model
    print(f"Loading Base Model {MODEL_NAME}...")
    # Determine device map
    device_map = "auto" if torch.cuda.is_available() else "cpu"
    print(f"Device Map: {device_map}")
    
    # Check for fp16
    use_fp16 = torch.cuda.is_available() and train_args_dict.get('fp16', False)
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map=device_map,
        torch_dtype=torch.float16 if use_fp16 else torch.float32,
    )
    
    # Enable gradient checkpointing if needed (skipping for tiny model speed on cpu/small gpu)
    # model.gradient_checkpointing_enable()

    # 5. Apply LoRA
    print("Applying LoRA adapters...")
    peft_config = LoraConfig(**lora_config_dict)
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 6. Setup Trainer
    # Need to convert dict to TrainingArguments
    # filter out unknown args if any, or just pass
    
    # Ensure output dir exists
    output_dir = train_args_dict.get("output_dir", "outputs/checkpoints")
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_args_dict.get("num_train_epochs", 3),
        per_device_train_batch_size=train_args_dict.get("per_device_train_batch_size", 2),
        gradient_accumulation_steps=train_args_dict.get("gradient_accumulation_steps", 4),
        learning_rate=float(train_args_dict.get("learning_rate", 2e-4)),
        fp16=use_fp16,
        logging_steps=train_args_dict.get("logging_steps", 1),
        eval_strategy="steps", # Evaluate every few steps
        eval_steps=10, 
        save_strategy=train_args_dict.get("save_strategy", "no"),
        logging_dir="training/logs",
        report_to="none", # disable wandb/tensorboard for simple file logging
        use_cpu=not torch.cuda.is_available()
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    # 7. Train
    print("Starting training...")
    trainer.train()
    
    # 8. Save
    print(f"Saving model to {output_dir}...")
    trainer.save_model(output_dir)
    
    # Save logs manually to training/train_logs.txt
    logs = trainer.state.log_history
    with open("training/train_logs.txt", "w") as f:
        json.dump(logs, f, indent=2)
    print("Logs saved.")

if __name__ == "__main__":
    main()
