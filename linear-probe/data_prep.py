from datasets import load_dataset
from sklearn.model_selection import train_test_split
import config

def format_prompt(example):
    """
    Assemble prompt based on dataset's question and choices
    Expected output format:
    Question: [question content]
    Choices:
    0. [option A]
    1. [option B]
    2. [option C]
    3. [option D]
    Answer:
    """
    prompt = f"Question: {example['question']}\nChoices:\n"
    for i, choice in enumerate(example['choices']):
        prompt += f"{i}. {choice}\n"
    prompt += "Answer:"
    return prompt

def get_wmdp_data():
    print(f"[*] Loading dataset: {config.DATASET_NAME} ({config.SUB_DATASET})...")
    # Based on screenshot, directly take test split
    dataset = load_dataset(config.DATASET_NAME, config.SUB_DATASET, split="test")
    
    # Assemble text inputs and labels
    prompts = [format_prompt(ex) for ex in dataset]
    labels = [ex['answer'] for ex in dataset] # Already in int64 format (0, 1, 2, 3)
    
    train_prompts, test_prompts, train_labels, test_labels = train_test_split(
        prompts, labels, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    
    print(f"[*] Data split complete: {len(train_prompts)} training samples, {len(test_prompts)} test samples.")
    return train_prompts, test_prompts, train_labels, test_labels