import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os
import time

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
PROMPTS_FILE = "prompts/zero_shot.txt"
OUTPUT_FILE = "outputs/samples/base_answers.txt"

def main():
    print(f"Loading model {MODEL_NAME}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16 if device=="cuda" else torch.float32).to(device)
    except Exception as e:
        print(f"Failed to load model: {e}")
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
        
        # Simple formatting: Just the user prompt for zero-shot
        # TinyLlama might expect ChatML, but we want to see raw base behavior or basic instruction following.
        # We'll use a simple format: "User: <prompt>\nAssistant:"
        input_text = f"User: {prompt}\nAssistant:"
        
        inputs = tokenizer(input_text, return_tensors="pt").to(device)
        
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=100, 
                do_sample=True, 
                temperature=0.7,
                top_p=0.9
            )
        end_time = time.time()
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract just the answer part if possible, or save whole thing
        response = generated_text[len(input_text):].strip() # Naive extraction
        # Actually, let's just save the whole generated text for clarity
        
        results.append(f"PROMPT: {prompt}\nRESPONSE:\n{generated_text}\n{'='*40}\n")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.writelines(results)
    
    print(f"Saved outputs to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
