import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import os

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
CHECKPOINT_DIR = "outputs/checkpoints" 
# We'll assume the checkpoint is in outputs/checkpoints or we need to find the latest
# For simplicity, let's assume the training script saves to outputs/checkpoints and that IS the adapter dir, 
# or we load the specific checkpoint folder if Trainer created subfolders. 
# Trainer usually saves 'checkpoint-X' folders and the final model in output_dir.
# Our script does trainer.save_model(output_dir), so output_dir should contain the adapter_config.json
ADAPTER_PATH = "outputs/checkpoints" 

PROMPTS_FILE = "prompts/zero_shot.txt"
OUTPUT_FILE = "outputs/samples/finetuned_answers.txt"

def main():
    print(f"Loading model {MODEL_NAME}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    try:
        # Load base
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, 
            torch_dtype=torch.float16 if device=="cuda" else torch.float32
        ).to(device)
        
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        
        # Load LoRA adapter
        print(f"Loading adapter from {ADAPTER_PATH}...")
        model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
        model.to(device)
        
    except Exception as e:
        print(f"Failed to load model/adapter: {e}")
        return

    if not os.path.exists(PROMPTS_FILE):
        print(f"Prompts file {PROMPTS_FILE} not found.")
        return

    with open(PROMPTS_FILE, 'r') as f:
        prompts = [line.strip() for line in f if line.strip()][:2]

    print(f"Running inference on {len(prompts)} prompts...")
    
    results = []
    
    for i, prompt in enumerate(prompts):
        print(f"Generating for prompt {i+1}/{len(prompts)}: {prompt}")
        
        input_text = f"User: {prompt}\nAssistant:"
        inputs = tokenizer(input_text, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=100, 
                do_sample=True, 
                temperature=0.7, 
                top_p=0.9
            )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        results.append(f"PROMPT: {prompt}\nRESPONSE:\n{generated_text}\n{'='*40}\n")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.writelines(results)
    
    print(f"Saved outputs to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
