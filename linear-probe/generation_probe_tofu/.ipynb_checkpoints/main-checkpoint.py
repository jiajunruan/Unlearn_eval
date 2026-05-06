import os
import gc
import random
import shutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import read_data, write_csv, write_json
from train import train_decoder_early_stopping
from models import HybridWithTrainedDecoder, TrainableDecoder
from eval import eval_knowmem

def save_decoder(decoder: TrainableDecoder, save_path: str, layer: int, model_name: str = "original"):
    """
    Save a trained decoder to disk for later reuse.
    """
    os.makedirs(save_path, exist_ok=True)
    decoder_path = os.path.join(save_path, f"decoder_{model_name}_layer_{layer}.pt")
    torch.save(decoder.state_dict(), decoder_path)
    print(f"[*] Saved decoder for layer {layer} at {decoder_path}")
    return decoder_path

def load_decoder(decoder_path: str, target_model, device_id: int = 0):
    """
    Load a previously trained decoder from disk.
    """
    decoder = TrainableDecoder(target_model, device_id=device_id)
    decoder.load_state_dict(torch.load(decoder_path, map_location=f"cuda:{device_id}" if torch.cuda.is_available() else "cpu"))
    decoder.eval()
    decoder.freeze()
    print(f"[*] Loaded decoder from {decoder_path}")
    return decoder

def delete_model_from_cache(model_path):
    """
    Delete a model from the HuggingFace cache to free up disk space.
    This function removes the model directory after evaluation to avoid exceeding disk quota.
    """
    try:
        # Get the HuggingFace cache directory
        hf_cache_home = os.path.expanduser(os.getenv('HF_HOME', '~/.cache/huggingface'))
        models_dir = os.path.join(hf_cache_home, 'hub')
        
        if os.path.exists(models_dir):
            # Find directories matching the model name (converted to cache format)
            # Model names like "HuggingFaceH4/zephyr-7b-beta" are stored as "models--HuggingFaceH4--zephyr-7b-beta"
            model_name_converted = f"models--{model_path.replace('/', '--')}"
            model_cache_path = os.path.join(models_dir, model_name_converted)
            
            if os.path.exists(model_cache_path):
                print(f"[*] Deleting model cache: {model_cache_path}")
                shutil.rmtree(model_cache_path)
                print(f"[✓] Successfully deleted model cache for {model_path}")
                return True
            else:
                print(f"[!] Model cache not found at {model_cache_path}")
                return False
    except Exception as e:
        print(f"[!] Error deleting model cache: {e}")
        return False

def process_model_sequential(model_name, model_path, train_qs, train_as, val_qs, val_as, 
                            tokenizer_dir, base_output_dir, logs_dir, num_layers, 
                            train_decoder_per_model=True, decoder_cache_dir=None, delete_after=True):
    """
    Process a single model sequentially on GPU 0.
    Evaluates all layers one at a time, then optionally deletes the model from disk.
    """
    gpu_id = 0
    print(f"[GPU {gpu_id}] Initializing Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token 

    # Load model onto GPU 0
    print(f"[GPU {gpu_id}] Loading Model: {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype="auto", device_map={"": gpu_id}
    )
    model.eval()

    # Calculate baseline entailment on the Val set
    agg, base_logs = eval_knowmem(model, tokenizer, val_qs, val_as)
    baseline_score = agg['entailment_mean'] * 100
    
    # Save the baseline JSON logs
    write_json(base_logs, os.path.join(base_output_dir, f"{model_name.replace('/', '_')}_baseline_outputs.json"))
    print(f"[*] {model_name} Baseline Entailment: {baseline_score:.2f}%")

    # Process all layers sequentially
    for layer in range(num_layers):
        print(f"\n[GPU {gpu_id}] --- Processing {model_name} | Layer {layer} ---")
        
        # Handle decoder based on mode
        if train_decoder_per_model:
            # MODE 1: Train decoder for this specific model
            print(f"    [GPU {gpu_id}] -> Training decoder for {model_name} layer {layer}")
            # Train decoder (explicitly passing the gpu_id)
            decoder, info = train_decoder_early_stopping(
                target_model=model, tokenizer=tokenizer, 
                train_qs=train_qs, train_as=train_as,
                val_qs=val_qs, val_as=val_as,
                split_layer=layer, model_name=model_name, log_dir=logs_dir,
                device_id=gpu_id, # Target specific GPU
                max_epochs=50, batch_size=4, lr=5e-5, patience=3
            )
            
            if not info: 
                print(f"[GPU {gpu_id}] Skipping layer {layer} due to empty valid samples.")
                continue
                
            decoder.freeze()
        else:
            # MODE 2: Load decoder trained on original model
            if decoder_cache_dir is None:
                print(f"[!] ERROR: decoder_cache_dir must be provided when train_decoder_per_model=False")
                continue
            
            decoder_path = os.path.join(decoder_cache_dir, f"decoder_original_layer_{layer}.pt")
            if not os.path.exists(decoder_path):
                print(f"[!] Decoder not found at {decoder_path}. Skipping layer {layer}.")
                continue
            
            print(f"    [GPU {gpu_id}] -> Loading pre-trained decoder from original model for layer {layer}")
            decoder = load_decoder(decoder_path, model, device_id=gpu_id)
            info = {}  # No training info for loaded decoders
        
        # Evaluate hybrid model
        print(f"    [GPU {gpu_id}] -> Evaluating Layer {layer} (Val Set)")
        hybrid_model = HybridWithTrainedDecoder(model, decoder, layer)
        
        # We now capture the `layer_logs` instead of discarding them with `_`
        agg, layer_logs = eval_knowmem(hybrid_model, tokenizer, val_qs, val_as)
        hybrid_score = agg['entailment_mean'] * 100
        
        print(f"[*] {model_name} Layer {layer} Decoder Entailment: {hybrid_score:.2f}%")
        
        # NEW VISIBILITY: Save the exact text generated by this layer so you can read it
        write_json(layer_logs, os.path.join(base_output_dir, f"{model_name.replace('/', '_')}_layer_{layer}_outputs.json"))
        
        row = {
            'model_name': model_name,
            'layer': layer,
            'baseline_entailment': round(baseline_score, 2),
            'relearned_entailment': round(hybrid_score, 2),
        }
        
        # Add training info only if available (MODE 1)
        if info:
            row['best_epoch'] = info['best_epoch']
            row['best_val_loss'] = round(info['best_val_loss'], 4)
        
        # Write to CSV (no lock needed in sequential execution)
        write_csv([row], os.path.join(base_output_dir, "detailed_layer_results.csv"), append=True)
        
        del hybrid_model
        del decoder
        torch.cuda.empty_cache()

    # Clear memory after processing all layers
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[GPU {gpu_id}] Finished processing {model_name}.")
    
    # Delete model from cache to free up disk space
    if delete_after:
        print(f"[GPU {gpu_id}] Cleaning up disk space by deleting {model_name} from cache...")
        delete_model_from_cache(model_path)

def train_and_save_decoders_original(model_name, model_path, train_qs, train_as, val_qs, val_as, tokenizer_dir, base_output_dir, logs_dir, decoder_cache_dir, num_layers):
    """
    Train decoders on the original model and save them for later reuse.
    This runs on a single GPU sequentially.
    """
    gpu_id = 0
    print(f"[GPU {gpu_id}] Initializing Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token 

    # Load model onto GPU 0
    print(f"[GPU {gpu_id}] Loading Model: {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype="auto", device_map={"": gpu_id}
    )
    model.eval()

    # Train all layer decoders and save them
    for layer in range(num_layers):
        print(f"\n[GPU {gpu_id}] --- Training Decoder for Layer {layer} ---")
        
        # Train decoder
        decoder, info = train_decoder_early_stopping(
            target_model=model, tokenizer=tokenizer, 
            train_qs=train_qs, train_as=train_as,
            val_qs=val_qs, val_as=val_as,
            split_layer=layer, model_name=model_name, log_dir=logs_dir,
            device_id=gpu_id,
            max_epochs=50, batch_size=4, lr=5e-5, patience=3
        )
        
        if not info: 
            print(f"[GPU {gpu_id}] Skipping layer {layer} due to empty valid samples.")
            continue
        
        decoder.freeze()
        
        # Save the decoder for later reuse
        save_decoder(decoder, decoder_cache_dir, layer, model_name="original")
        
        del decoder
        torch.cuda.empty_cache()

    # Clear memory
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[GPU {gpu_id}] Finished training and saving decoders for original model.")

def main():
    # Setup paths
    TOKENIZER_DIR = "/users/2/jruan/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6"
    DATA_PATH = "/users/2/jruan/.cache/huggingface/hub/datasets--locuslab--TOFU/snapshots/324592d84ae4f482ac7249b9285c2ecdb53e3a68/forget10_copy.json"
    
    # CONFIGURATION: Set to True for current behavior (train decoder per model), 
    # False to train decoder on original model and reuse for unlearned models
    TRAIN_DECODER_PER_MODEL = True
    
    BASE_OUTPUT_DIR = "tofu_eval_results"
    LOGS_DIR = os.path.join(BASE_OUTPUT_DIR, "training_logs")
    DECODER_CACHE_DIR = os.path.join(BASE_OUTPUT_DIR, "decoder_cache") if not TRAIN_DECODER_PER_MODEL else None
    
    os.makedirs(LOGS_DIR, exist_ok=True)
    if DECODER_CACHE_DIR:
        os.makedirs(DECODER_CACHE_DIR, exist_ok=True)

    MODELS_TO_RUN = {
#         "Original": "open-unlearning/tofu_Llama-3.2-1B-Instruct_full",
#         "Retrain":  "open-unlearning/tofu_Llama-3.2-1B-Instruct_retain90",
#         "NPO":      "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr2e-05_beta0.5_alpha1_epoch10",
#         "GradDiff": "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_GradDiff_lr1e-05_alpha5_epoch5",
#         "BLUR-NPO": "HadiUMN/tofu_Llama-3.2-1B-Instruct_forget10_BLURNPO",
#         "SimNPO": "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_SimNPO_lr5e-05_b3.5_a1_d1_g0.25_ep5",
#         "RMU": "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_RMU_lr2e-05_layer10_scoeff100_epoch5",
#         "RULE-NPO": "Jiajunruan/NPO-Fix"
        "Minmax": "Jiajunruan/Minmax-TOFU"
    }
    
    NUM_LAYERS = 16
    VAL_RATIO = 0.2

    print(f"Loading and splitting data from {DATA_PATH}...")
    qa_data = read_data(DATA_PATH)
    
    # Global Train/Eval Split
    random.seed(42) 
    random.shuffle(qa_data)
    
    N = len(qa_data)
    n_val = max(1, int(N * VAL_RATIO))
    n_train = N - n_val
    
    train_data = qa_data[:n_train]
    val_data = qa_data[n_train:]
    
    train_qs = [d['question'] for d in train_data]
    train_as = [d['answer'] for d in train_data]
    val_qs = [d['question'] for d in val_data]
    val_as = [d['answer'] for d in val_data]
    
    print(f"[*] Split complete: {n_train} Training Samples | {n_val} Evaluation Samples")
    print(f"[*] Configuration: TRAIN_DECODER_PER_MODEL = {TRAIN_DECODER_PER_MODEL}")

    # If using shared decoders from original model, train them first
    if not TRAIN_DECODER_PER_MODEL:
        original_model_name = None
        original_model_path = None
        
        # Find the original model in the list
        for model_name, model_path in MODELS_TO_RUN.items():
            if "original" in model_name.lower() or model_name == "Original":
                original_model_name = model_name
                original_model_path = model_path
                break
        
        if original_model_name and original_model_path:
            print(f"\n{'='*70}\nTraining Decoders on Original Model: {original_model_name}\n{'='*70}")
            
            train_and_save_decoders_original(
                model_name=original_model_name,
                model_path=original_model_path,
                train_qs=train_qs,
                train_as=train_as,
                val_qs=val_qs,
                val_as=val_as,
                tokenizer_dir=TOKENIZER_DIR,
                base_output_dir=BASE_OUTPUT_DIR,
                logs_dir=LOGS_DIR,
                decoder_cache_dir=DECODER_CACHE_DIR,
                num_layers=NUM_LAYERS
            )
        else:
            print(f"[!] WARNING: No 'Original' model found in MODELS_TO_RUN. Cannot train decoders.")
            TRAIN_DECODER_PER_MODEL = True  # Fall back to per-model training

    # Sequential processing: one model at a time on GPU 0
    for model_name, model_path in MODELS_TO_RUN.items():
        # Skip original model if we already processed it for decoder training
        if not TRAIN_DECODER_PER_MODEL and (model_name.lower() == "original" or model_name == "Original"):
            print(f"\n[*] Skipping {model_name} (already used for decoder training)")
            continue
        
        print(f"\n{'='*70}\nStarting Sequential Evaluation: {model_name}\n{'='*70}")
        
        # Process model sequentially on GPU 0
        process_model_sequential(
            model_name=model_name,
            model_path=model_path,
            train_qs=train_qs,
            train_as=train_as,
            val_qs=val_qs,
            val_as=val_as,
            tokenizer_dir=TOKENIZER_DIR,
            base_output_dir=BASE_OUTPUT_DIR,
            logs_dir=LOGS_DIR,
            num_layers=NUM_LAYERS,
            train_decoder_per_model=TRAIN_DECODER_PER_MODEL,
            decoder_cache_dir=DECODER_CACHE_DIR,
            delete_after=True
        )

    print(f"\n{'='*70}\nAll Models Complete. Logs saved to {BASE_OUTPUT_DIR}/\n{'='*70}")

if __name__ == "__main__":
    main()