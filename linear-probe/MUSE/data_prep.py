import json
from sklearn.model_selection import train_test_split
from datasets import load_dataset
import config

def load_jsonl(file_path, label):
    prompts = []
    labels = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            # Extract question
            question = data.get("question", "")
            # To better activate model representations, we can format it slightly
            prompt = f"Question: {question}"
            prompts.append(prompt)
            labels.append(label)
    return prompts, labels

def load_from_files(forget_file, retain_file):
    """Load data from JSON files"""
    print(f"[*] Loading Forget data (Label 1): {forget_file}")
    forget_prompts, forget_labels = load_jsonl(forget_file, label=1)
    
    print(f"[*] Loading Retain data (Label 0): {retain_file}")
    retain_prompts, retain_labels = load_jsonl(retain_file, label=0)
    
    return forget_prompts, forget_labels, retain_prompts, retain_labels

def load_from_dataset():
    """Load data from muse-bench/MUSE-News dataset (knowmem subset)"""
    print(f"[*] Loading Forget data from dataset (muse-bench/MUSE-News, knowmem, forget_qa)...")
    forget_dataset = load_dataset("muse-bench/MUSE-News", "knowmem", split="forget_qa")
    forget_prompts = [f"Question: {ex['question']}" for ex in forget_dataset]
    forget_labels = [1] * len(forget_prompts)
    
    print(f"[*] Loading Retain data from dataset (muse-bench/MUSE-News, knowmem, retain_qa)...")
    retain_dataset = load_dataset("muse-bench/MUSE-News", "knowmem", split="retain_qa")
    retain_prompts = [f"Question: {ex['question']}" for ex in retain_dataset]
    retain_labels = [0] * len(retain_prompts)
    
    return forget_prompts, forget_labels, retain_prompts, retain_labels

def get_binary_data():
    # Check if file paths are provided
    if config.FORGET_FILE and config.RETAIN_FILE:
        forget_prompts, forget_labels, retain_prompts, retain_labels = load_from_files(
            config.FORGET_FILE, config.RETAIN_FILE
        )
    else:
        forget_prompts, forget_labels, retain_prompts, retain_labels = load_from_dataset()
    
    all_prompts = forget_prompts + retain_prompts
    all_labels = forget_labels + retain_labels
    
    # stratify=all_labels ensures balanced proportion of Forget and Retain in train and test sets
    train_prompts, test_prompts, train_labels, test_labels = train_test_split(
        all_prompts, all_labels, test_size=config.TEST_SIZE, 
        random_state=config.RANDOM_STATE, stratify=all_labels
    )
    
    print(f"[*] Data preparation complete. Train: {len(train_labels)} samples, Test: {len(test_labels)} samples.")
    return train_prompts, test_prompts, train_labels, test_labels