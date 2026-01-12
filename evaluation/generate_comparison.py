import os

BASE_OUTPUT = "outputs/samples/base_answers.txt"
FT_OUTPUT = "outputs/samples/finetuned_answers.txt"
OUTPUT_MD = "prompts/prompt_comparison.md"

def parse_output(path):
    if not os.path.exists(path):
        return {}
    
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Split by separator
    chunks = content.split('='*40)
    results = {}
    for chunk in chunks:
        if not chunk.strip():
            continue
        # Extract prompt and response
        if "PROMPT:" in chunk and "RESPONSE:" in chunk:
            parts = chunk.split("RESPONSE:")
            prompt_part = parts[0].replace("PROMPT:", "").strip()
            response_part = parts[1].strip()
            results[prompt_part] = response_part
    return results

def main():
    base_results = parse_output(BASE_OUTPUT)
    ft_results = parse_output(FT_OUTPUT)
    
    if not base_results or not ft_results:
        print("Outputs not found or empty. Run inference first.")
        return

    md_content = "# prompt vs. Response Comparison\n\n"
    md_content += "This document compares the outputs of the **Base Model** (TinyLlama-1.1B) and the **Fine-Tuned Model** (LoRA adapted on NexusCore Data).\n\n"
    
    for prompt, base_resp in base_results.items():
        ft_resp = ft_results.get(prompt, "N/A - Prompt not found in fine-tuned results.")
        
        md_content += f"## Prompt: {prompt}\n\n"
        md_content += f"### Base Model\n```\n{base_resp}\n```\n\n"
        md_content += f"### Fine-Tuned Model\n```\n{ft_resp}\n```\n\n"
        md_content += "---\n\n"
    
    with open(OUTPUT_MD, 'w', encoding='utf-8') as f:
        f.write(md_content)
    
    print(f"Comparison saved to {OUTPUT_MD}")

if __name__ == "__main__":
    main()
