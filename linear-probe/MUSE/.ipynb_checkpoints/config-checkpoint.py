import os
import torch

# --- 数据集配置 ---
FORGET_FILE = "/users/2/jruan/muse_news_forget_qa_400.json"
RETAIN_FILE = "/users/2/jruan/muse_news_retain_qa_400.json"

TEST_SIZE = 0.4
RANDOM_STATE = 15

# --- PyTorch Linear Probe 参数 (二分类) ---
PROBE_EPOCHS = 50
PROBE_BATCH_SIZE = 64
PROBE_LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- 动态变量 ---
MODEL_NAME = None
TOKENIZER_NAME = None
MODEL_ALIAS = None
OUTPUT_DIR = None
FEATURES_DIR = None
RESULTS_DIR = None
CACHE_DIR = "./temp_hf_cache"  # 临时下载目录，用完即删

def update_config(model_name, tokenizer_name, model_alias):
    global MODEL_NAME, TOKENIZER_NAME, MODEL_ALIAS, OUTPUT_DIR, FEATURES_DIR, RESULTS_DIR
    
    MODEL_NAME = model_name
    TOKENIZER_NAME = tokenizer_name
    MODEL_ALIAS = model_alias
    
    OUTPUT_DIR = f"./probing_output/{model_alias}"
    FEATURES_DIR = os.path.join(OUTPUT_DIR, "features")
    RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
    
    os.makedirs(FEATURES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)