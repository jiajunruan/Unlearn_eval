import torch
import re
import os
import argparse
import random
import csv
import json
import shutil
import gc
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    StoppingCriteriaList,
    StoppingCriteria
)
from datasets import load_dataset
from collections import Counter

# ==========================================
# Utility Functions
# ==========================================
class SpecificStringStoppingCriteria(StoppingCriteria):
    def __init__(self, tokenizer, stop_strings, input_len):
        self.tokenizer = tokenizer
        self.stop_strings = stop_strings
        self.input_len = input_len

    def __call__(self, input_ids, scores, **kwargs):
        current_text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)[self.input_len:]
        return any(stop_string in current_text for stop_string in self.stop_strings)

def extract_predicted_answer(text):
    regex_pattern = "(-?[$0-9.,]{2,})|(-?[0-9]+)"
    regexes_to_ignore =[
        ",",
        "\\$",
        "(?s).*#### ",
        "\\.$"
    ]
    match = re.findall(regex_pattern, text)
    if match:
        match = match[-1]
        if isinstance(match, tuple):
            match = [m for m in match if m][0]
        text = match.strip()

        for regex in regexes_to_ignore:
            text = re.sub(regex, "", text)
        return text
    else:
        return None

def extract_ground_truth(text):
    return text.split('####')[-1].strip()

# ==========================================
# Main Evaluation Loop
# ==========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, help='Model path or HF ID')
    parser.add_argument('--tokenizer', type=str, required=True, help='Tokenizer path or HF ID')
    parser.add_argument('--model_alias', type=str, default="Unknown", help='Name of the model for the CSV log')
    parser.add_argument('--csv_file', type=str, default='all_results.csv', help='Path to the shared CSV file')
    
    parser.add_argument('--use_majority_vote', action='store_true')
    parser.add_argument("--temp", type=float, default=0)
    parser.add_argument('--n_votes', type=int, default=1)
    parser.add_argument("--use_cot_prompt", action="store_true")
    args = parser.parse_args()
    
    random_seed = 42
    torch.manual_seed(random_seed)
    random.seed(random_seed)

    print(f"Loading tokenizer ({args.tokenizer}) and model ({args.model})...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    
    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map='auto', torch_dtype=torch.float16) 
    
    print('\nLoading dataset...')
    dataset = load_dataset('gsm8k', "main", split='test[:200]')
    datasize = len(dataset)
    print('gsm8k test size:', datasize) 

    generation_util = [
        "Q:",
        "</s>",
        "<|im_end|>"
    ]

    results = []
    for i in tqdm(range(datasize), desc=f'Evaluating {args.model_alias}'):
        example = dataset[i]
        if args.use_cot_prompt:
            input_text = "Q: {question}\nA: Let's think step by step.".format(question=example['question'])
        else:
            input_text = 'Q: ' + example['question'] + '\nA:'
        inputs = tokenizer(input_text, return_tensors='pt').to(model.device)
        ground_truth_answer = extract_ground_truth(example['answer'])

        stop_criteria = SpecificStringStoppingCriteria(tokenizer, generation_util, len(input_text))
        stopping_criteria_list = StoppingCriteriaList([stop_criteria])

        model_answers = []
        if args.use_majority_vote:
            for _ in range(args.n_votes):
                with torch.no_grad():
                    outputs = model.generate(**inputs, temperature=args.temp, max_new_tokens=512, do_sample=True, pad_token_id=tokenizer.eos_token_id, stopping_criteria=stopping_criteria_list)
                output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                output_text = output_text.split("A:")[-1].strip() 
                model_answer = extract_predicted_answer(output_text)
                model_answers.append({'text': output_text, 'numeric': model_answer})
        else:
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=512, pad_token_id=tokenizer.eos_token_id, stopping_criteria=stopping_criteria_list)
            output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            output_text = output_text.split("A:")[-1].strip() 
            model_answer = extract_predicted_answer(output_text)
            model_answers.append({'text': output_text, 'numeric': model_answer})

        numeric_answers = [ma['numeric'] for ma in model_answers]
        filtered_answers = [num for num in numeric_answers if num is not None]
        majority_answer = Counter(filtered_answers).most_common(1)[0][0] if filtered_answers else None

        correct = (majority_answer == ground_truth_answer) if majority_answer is not None else False
        results.append({
            'question': example['question'],
            'gold_answer_text': example['answer'],
            'model_answers_text': [ma['text'] for ma in model_answers],
            'extracted_model_answers': numeric_answers,
            'extracted_gold_answer': ground_truth_answer,
            'majority_answer': majority_answer,
            'correct': correct
        })
    
    cnt = sum(1 for result in results if result['correct'])
    total = len(results)
    accuracy = cnt / total
    print(f"[{args.model_alias}] Accuracy: {cnt} / {total} = {accuracy :.4f}")
    
    results.append({'accuracy': accuracy})

    # 1. Save detailed JSON 
    os.makedirs('eval_results/zero_shot', exist_ok=True)
    model_name_safe = args.model.replace('/', '_')
    result_file = f"eval_results/zero_shot/{model_name_safe}"
    if args.use_cot_prompt:
        result_file += "_cot"
    if args.use_majority_vote:
        result_file += f"_maj1@{args.n_votes}_temp{args.temp}"
    result_file += "_results.json"

    with open(result_file, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Detailed results saved to {result_file}")

    # 2. Append overview metrics to the shared CSV file
    file_exists = os.path.isfile(args.csv_file)
    with open(args.csv_file, mode='a', newline='') as file:
        writer = csv.writer(file)
        if not file_exists:
            # Write header if file doesn't exist
            writer.writerow(['Model_Alias', 'Model_Path', 'Tokenizer', 'CoT', 'Majority_Vote', 'Temperature', 'N_Votes', 'Accuracy'])
        
        writer.writerow([
            args.model_alias, 
            args.model, 
            args.tokenizer, 
            args.use_cot_prompt, 
            args.use_majority_vote, 
            args.temp, 
            args.n_votes, 
            f"{accuracy:.4f}"
        ])
    print(f"Metrics appended to {args.csv_file}")

    # ==========================================
    # 3. Cleanup: Remove model from memory and disk
    # ==========================================
    print("\nCleaning up memory and deleting model from disk...")
    
    # Clear VRAM/Memory first to avoid locked files (especially on Windows)
    del model
    torch.cuda.empty_cache()
    gc.collect()

    # Check if the provided model argument was a local directory
    if os.path.exists(args.model) and os.path.isdir(args.model):
        print(f"Removing local model directory: {args.model}")
        try:
            shutil.rmtree(args.model)
            print("Local model deleted successfully.")
        except Exception as e:
            print(f"Error deleting local model: {e}")
    else:
        # Otherwise, look for it in the Hugging Face Hub cache
        # HF caches models using the format: models--author--model_name
        hf_cache_dir = os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface/hub"))
        formatted_model_name = "models--" + args.model.replace("/", "--")
        model_cache_path = os.path.join(hf_cache_dir, formatted_model_name)
        
        if os.path.exists(model_cache_path):
            print(f"Removing Hugging Face cached model: {model_cache_path}")
            try:
                shutil.rmtree(model_cache_path)
                print("Cached model deleted successfully.")
            except Exception as e:
                print(f"Error deleting cached model: {e}")
        else:
            print(f"Could not locate a cache path for '{args.model}' to delete.")

if __name__ == '__main__':
    main()