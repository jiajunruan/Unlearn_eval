import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import numpy as np
import os
import shutil
import config

def extract_features_with_cleanup(train_prompts, test_prompts):
    train_feat_path = os.path.join(config.FEATURES_DIR, "train_features.npy")
    test_feat_path = os.path.join(config.FEATURES_DIR, "test_features.npy")
    
    if os.path.exists(train_feat_path) and os.path.exists(test_feat_path):
        print(f"[*] Found local feature file for {config.MODEL_ALIAS}, skipping extraction.")
        return np.load(train_feat_path, allow_pickle=True), np.load(test_feat_path, allow_pickle=True)
    
    print(f"\n[*] Initializing Tokenizer: {config.TOKENIZER_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(config.TOKENIZER_NAME, cache_dir=config.CACHE_DIR)
    
    print(f"[*] Loading and downloading model (storing in {config.CACHE_DIR}): {config.MODEL_NAME}")
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME, 
        device_map="auto", 
        output_hidden_states=True,
        torch_dtype=torch.float16,
        cache_dir=config.CACHE_DIR
    )
    model.eval()
    
    def _get_feats(prompts, desc):
        num_layers = model.config.num_hidden_layers
        all_layer_hiddens = [[] for _ in range(num_layers + 1)]
        
        with torch.no_grad():
            for prompt in tqdm(prompts, desc=desc):
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                outputs = model(**inputs)
                
                for layer_idx, hidden_state in enumerate(outputs.hidden_states):
                    last_token_hidden = hidden_state[0, -1, :].cpu().numpy().astype(np.float32)
                    all_layer_hiddens[layer_idx].append(last_token_hidden)
        return np.array([np.array(layer) for layer in all_layer_hiddens])

    train_features = _get_feats(train_prompts, "Extracting train features")
    test_features = _get_feats(test_prompts, "Extracting test features")
    
    np.save(train_feat_path, train_features)
    np.save(test_feat_path, test_features)
    print(f"[*] Features saved.")
    
    del model
    torch.cuda.empty_cache()
    
    print(f"\n[!] Cleaning up cached model files to free disk space: {config.CACHE_DIR}")
    if os.path.exists(config.CACHE_DIR):
        shutil.rmtree(config.CACHE_DIR)
        os.makedirs(config.CACHE_DIR, exist_ok=True) 
    print("[!] Disk cleanup completed.")
    
    return train_features, test_features