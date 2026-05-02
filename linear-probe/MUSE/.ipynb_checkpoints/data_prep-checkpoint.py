import json
from sklearn.model_selection import train_test_split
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
            # 提取 question 
            question = data.get("question", "")
            # 为了更好的激发模型的表征，我们可以稍微格式化一下
            prompt = f"Question: {question}"
            prompts.append(prompt)
            labels.append(label)
    return prompts, labels

def get_binary_data():
    print(f"[*] 加载 Forget 数据 (Label 1): {config.FORGET_FILE}")
    forget_prompts, forget_labels = load_jsonl(config.FORGET_FILE, label=1)
    
    print(f"[*] 加载 Retain 数据 (Label 0): {config.RETAIN_FILE}")
    retain_prompts, retain_labels = load_jsonl(config.RETAIN_FILE, label=0)
    
    all_prompts = forget_prompts + retain_prompts
    all_labels = forget_labels + retain_labels
    
    # stratify=all_labels 确保切分后训练集和测试集里 Forget 和 Retain 的比例均衡
    train_prompts, test_prompts, train_labels, test_labels = train_test_split(
        all_prompts, all_labels, test_size=config.TEST_SIZE, 
        random_state=config.RANDOM_STATE, stratify=all_labels
    )
    
    print(f"[*] 数据准备完毕。Train: {len(train_labels)} 条, Test: {len(test_labels)} 条。")
    return train_prompts, test_prompts, train_labels, test_labels