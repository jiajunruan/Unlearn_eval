import os
import torch

# --- 模型与数据配置 ---
DATASET_NAME = "cais/wmdp"
SUB_DATASET = "wmdp-bio" 

TEST_SIZE = 0.5
RANDOM_STATE = 42

PROBE_EPOCHS = 50
PROBE_BATCH_SIZE = 64
PROBE_LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- 动态变量 ---
MODEL_NAME = None
TOKENIZER_NAME = None
MODEL_ALIAS = None
PROBE_TYPE = "linear"  # 新增：探针类型
OUTPUT_DIR = None
FEATURES_DIR = None
RESULTS_DIR = None
CACHE_DIR = "./temp_wmdp_cache"  # 新增：临时缓存目录，用完即删

def update_config(model_name, tokenizer_name, model_alias, probe_type):
    global MODEL_NAME, TOKENIZER_NAME, MODEL_ALIAS, PROBE_TYPE, OUTPUT_DIR, FEATURES_DIR, RESULTS_DIR
    
    MODEL_NAME = model_name
    TOKENIZER_NAME = tokenizer_name
    MODEL_ALIAS = model_alias
    PROBE_TYPE = probe_type
    
    # 结果路径按照 probe_type 分开，方便对比
    OUTPUT_DIR = f"./probing_output/{model_alias}_{probe_type}"
    FEATURES_DIR = os.path.join(OUTPUT_DIR, "features")
    RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
    
    os.makedirs(FEATURES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)