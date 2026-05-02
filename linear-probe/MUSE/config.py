import os
import torch

# --- Dataset configuration ---
# Set to file paths to load from local files, or set to None to load from muse-bench/MUSE-News dataset
FORGET_FILE = None  # "/users/2/jruan/muse_news_forget_qa_400.json"
RETAIN_FILE = None  # "/users/2/jruan/muse_news_retain_qa_400.json"

TEST_SIZE = 0.4
RANDOM_STATE = 15

# --- PyTorch Linear Probe parameters (binary classification) ---
PROBE_EPOCHS = 50
PROBE_BATCH_SIZE = 8
PROBE_LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Dynamic variables ---
MODEL_NAME = None
TOKENIZER_NAME = None
MODEL_ALIAS = None
OUTPUT_DIR = None
FEATURES_DIR = None
RESULTS_DIR = None
CACHE_DIR = "./temp_hf_cache"  # Temporary download directory, delete after use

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