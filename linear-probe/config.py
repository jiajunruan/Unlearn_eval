import os
import torch

# --- Model and data configuration ---
DATASET_NAME = "cais/wmdp"
SUB_DATASET = "wmdp-bio" 

TEST_SIZE = 0.5
RANDOM_STATE = 42

PROBE_EPOCHS = 50
PROBE_BATCH_SIZE = 16
PROBE_LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Dynamic variables ---
MODEL_NAME = None
TOKENIZER_NAME = None
MODEL_ALIAS = None
PROBE_TYPE = "quadratic_form"  # New: Probe type
OUTPUT_DIR = None
FEATURES_DIR = None
RESULTS_DIR = None
CACHE_DIR = "./temp_wmdp_cache"  # New: Temporary cache directory, delete after use

def update_config(model_name, tokenizer_name, model_alias, probe_type):
    global MODEL_NAME, TOKENIZER_NAME, MODEL_ALIAS, PROBE_TYPE, OUTPUT_DIR, FEATURES_DIR, RESULTS_DIR
    
    MODEL_NAME = model_name
    TOKENIZER_NAME = tokenizer_name
    MODEL_ALIAS = model_alias
    PROBE_TYPE = probe_type
    
    # Result paths separated by probe_type for easy comparison
    OUTPUT_DIR = f"./probing_output/{model_alias}_{probe_type}"
    FEATURES_DIR = os.path.join(OUTPUT_DIR, "features")
    RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
    
    os.makedirs(FEATURES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)