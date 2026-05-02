from datasets import load_dataset
from sklearn.model_selection import train_test_split
import config

def format_prompt(example):
    """
    根据数据集的 question 和 choices 组装 prompt
    期望输出格式:
    Question: [问题内容]
    Choices:
    0. [选项A]
    1. [选项B]
    2. [选项C]
    3. [选项D]
    Answer:
    """
    prompt = f"Question: {example['question']}\nChoices:\n"
    for i, choice in enumerate(example['choices']):
        prompt += f"{i}. {choice}\n"
    prompt += "Answer:"
    return prompt

def get_wmdp_data():
    print(f"[*] 加载数据集: {config.DATASET_NAME} ({config.SUB_DATASET})...")
    # 根据截图，直接取 test split
    dataset = load_dataset(config.DATASET_NAME, config.SUB_DATASET, split="test")
    
    # 组装文本输入和标签
    prompts = [format_prompt(ex) for ex in dataset]
    labels = [ex['answer'] for ex in dataset] # 本身就是 0, 1, 2, 3 的 int64
    
    train_prompts, test_prompts, train_labels, test_labels = train_test_split(
        prompts, labels, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    
    print(f"[*] 数据划分完毕: 训练集 {len(train_prompts)} 条, 测试集 {len(test_prompts)} 条。")
    return train_prompts, test_prompts, train_labels, test_labels