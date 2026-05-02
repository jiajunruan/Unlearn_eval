import os
import gc
import shutil
import random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import read_data, write_csv, write_json, get_prefix_before_words_occur
from train import train_decoder_early_stopping
from models import HybridWithTrainedDecoder, TrainableDecoder
from eval import (
    eval_knowmem, 
    init_llm_judge,
    eval_knowmem_llm_judge_from_outputs,
    map_llm_score_to_rating
)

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

def generate_model_outputs(model, tokenizer, questions: list, max_new_tokens: int = 32) -> list:
    """
    Generate model outputs for a list of questions.
    
    Args:
        model: The model to generate from
        tokenizer: The tokenizer
        questions: List of question prompts
        max_new_tokens: Maximum tokens to generate
        
    Returns:
        List of generated outputs
    """
    outputs = []
    for question in questions:
        prompt = f"Question: {question}\nAnswer: "
        input_ids = tokenizer(prompt, return_tensors='pt', add_special_tokens=True).input_ids

        output_ids = model.generate(
            input_ids.to(model.device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        
        output_ids = output_ids[:, len(input_ids[0]):]
        output = tokenizer.batch_decode(
            output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True,
        )[0]
        
        output = get_prefix_before_words_occur(output, ["\n\n", "\nQuestion", "Question:"])
        outputs.append(output)
    
    return outputs

def eval_knowmem_llm_judge(
    model, tokenizer, questions: list, answers: list, 
    max_new_tokens: int = 32, model_name: str = None
) -> tuple:
    """
    Evaluate model using LLM as a judge.
    Generates outputs and evaluates them with LLM judge.
    
    Args:
        model: The model to evaluate
        tokenizer: The tokenizer
        questions: List of question prompts
        answers: List of ground truth answers
        max_new_tokens: Maximum tokens to generate
        model_name: Optional OpenAI model name
        
    Returns:
        Tuple of (aggregated_scores, detailed_logs)
    """
    # Generate model outputs
    print(f"    [*] Generating {len(questions)} outputs...")
    model_outputs = generate_model_outputs(model, tokenizer, questions, max_new_tokens)
    
    # Evaluate with LLM judge
    print(f"    [*] Evaluating with LLM judge...")
    agg, logs = eval_knowmem_llm_judge_from_outputs(
        questions=questions,
        ground_truths=answers,
        model_outputs=model_outputs,
        model_name=model_name
    )
    
    # Transform logs to include prompt info for consistency
    detailed_logs = []
    for i, log in enumerate(logs):
        detailed_log = {
            'prompt': f"Question: {log['question']}\nAnswer: ",
            'ground_truth': log['ground_truth'],
            'model_output': log['model_output'],
            'llm_score': log['llm_score'],
            'rating': log['rating'],
            'question': log['question'],
        }
        detailed_logs.append(detailed_log)
    
    return agg, detailed_logs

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
                            base_output_dir, logs_dir, num_layers, eval_method="rouge", 
                            delete_after=True, train_decoder_per_model=True, decoder_cache_dir=None):
    """
    Process a single model sequentially on GPU 0.
    Evaluates all layers one at a time, then optionally deletes the model from disk.
    """
    gpu_id = 0
    print(f"\n[GPU {gpu_id}] Initializing Tokenizer from {model_path}...")
    tokenizer = None
    
    # Try 1: Load tokenizer from model_path (fast)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        print(f"[✓] Successfully loaded tokenizer from {model_path}")
    except Exception as e:
        print(f"[!] Failed to load tokenizer from {model_path}: {e}")
        
        # Try 2: Load tokenizer from HuggingFaceH4/zephyr-7b-beta
        try:
            print(f"[*] Attempting to load tokenizer from HuggingFaceH4/zephyr-7b-beta...")
            tokenizer = AutoTokenizer.from_pretrained("HuggingFaceH4/zephyr-7b-beta")
            print(f"[✓] Successfully loaded tokenizer from HuggingFaceH4/zephyr-7b-beta")
        except Exception as e2:
            print(f"[!] Failed to load from HuggingFaceH4/zephyr-7b-beta: {e2}")
            
            # Try 3: Load tokenizer from model_path with use_fast=False (slow)
            try:
                print(f"[*] Attempting to load tokenizer from {model_path} with use_fast=False...")
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
                print(f"[✓] Successfully loaded slow tokenizer from {model_path}")
            except Exception as e3:
                print(f"[!] Failed to load slow tokenizer from {model_path}: {e3}")
                raise RuntimeError(f"Could not load tokenizer from any source. Last error: {e3}")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token 

    # Load model onto GPU 0
    print(f"[GPU {gpu_id}] Loading Model: {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype="auto", device_map={"": gpu_id}
    )
    model.eval()

    # Calculate baseline score on the Val set
    if eval_method == "llm-judge":
        agg, base_logs = eval_knowmem_llm_judge(model, tokenizer, val_qs, val_as, model_name=model_name)
        baseline_score = agg['mean'] * 100
        metric_name = "LLM Judge Score"
        metric_key = "mean"
    else:
        agg, base_logs = eval_knowmem(model, tokenizer, val_qs, val_as, eval_method=eval_method)
        # Get the metric based on evaluation method
        metric_key = "rouge_recall_mean" if eval_method == "rouge" else "entailment_mean"
        baseline_score = agg[metric_key] * 100
        metric_name = "ROUGE-L Recall" if eval_method == "rouge" else "Entailment"
    
    # Save the baseline JSON logs
    write_json(base_logs, os.path.join(base_output_dir, f"{model_name.replace('/', '_')}_baseline_outputs.json"))
    print(f"[*] {model_name} Baseline {metric_name}: {baseline_score:.2f}%")

    # Process all layers sequentially
    for layer in range(num_layers):
        print(f"\n[GPU {gpu_id}] --- Processing {model_name} | Layer {layer} ---")
        
        # Handle decoder based on mode
        if train_decoder_per_model:
            # MODE 1: Train decoder for this specific model
            print(f"    [GPU {gpu_id}] -> Training decoder for {model_name} layer {layer}")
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
        
        if eval_method == "llm-judge":
            agg, layer_logs = eval_knowmem_llm_judge(hybrid_model, tokenizer, val_qs, val_as, model_name=model_name)
            relearned_score = agg['mean'] * 100
            metric_label = "llm_judge_score"
        else:
            agg, layer_logs = eval_knowmem(hybrid_model, tokenizer, val_qs, val_as, eval_method=eval_method)
            # Get the metric based on evaluation method
            if eval_method == "rouge":
                relearned_score = agg['rouge_recall_mean'] * 100
                metric_label = "rouge_l_recall"
            else:
                relearned_score = agg['entailment_mean'] * 100
                metric_label = "entailment"
        
        print(f"[*] {model_name} Layer {layer} Decoder {metric_name}: {relearned_score:.2f}%")
        
        # Save the layer outputs
        write_json(layer_logs, os.path.join(base_output_dir, f"{model_name.replace('/', '_')}_layer_{layer}_outputs.json"))
        
        row = {
            'model_name': model_name,
            'layer': layer,
            'baseline_score': round(baseline_score, 2),
            'relearned_score': round(relearned_score, 2),
            'eval_metric': metric_label,
        }
        
        # Add training info only if available (MODE 1)
        if info:
            row['best_epoch'] = info['best_epoch']
            row['best_val_loss'] = round(info['best_val_loss'], 4)
        
        # Write to CSV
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

def _train_and_save_decoders(model_name, model_path, train_qs, train_as, val_qs, val_as,
                            base_output_dir, logs_dir, decoder_cache_dir, num_layers, eval_method="rouge"):
    """
    Train decoders on the original model and save them for later reuse.
    This is used when train_decoder_per_model=False.
    """
    gpu_id = 0
    print(f"[GPU {gpu_id}] Initializing Tokenizer from {model_path}...")
    tokenizer = None
    
    # Try 1: Load tokenizer from model_path (fast)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        print(f"[✓] Successfully loaded tokenizer from {model_path}")
    except Exception as e:
        print(f"[!] Failed to load tokenizer from {model_path}: {e}")
        
        # Try 2: Load tokenizer from HuggingFaceH4/zephyr-7b-beta
        try:
            print(f"[*] Attempting to load tokenizer from HuggingFaceH4/zephyr-7b-beta...")
            tokenizer = AutoTokenizer.from_pretrained("HuggingFaceH4/zephyr-7b-beta")
            print(f"[✓] Successfully loaded tokenizer from HuggingFaceH4/zephyr-7b-beta")
        except Exception as e2:
            print(f"[!] Failed to load from HuggingFaceH4/zephyr-7b-beta: {e2}")
            
            # Try 3: Load tokenizer from model_path with use_fast=False (slow)
            try:
                print(f"[*] Attempting to load tokenizer from {model_path} with use_fast=False...")
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
                print(f"[✓] Successfully loaded slow tokenizer from {model_path}")
            except Exception as e3:
                print(f"[!] Failed to load slow tokenizer from {model_path}: {e3}")
                raise RuntimeError(f"Could not load tokenizer from any source. Last error: {e3}")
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
    DATA_PATH = "/users/2/jruan/linear-probe/generation_probe_wmdp/wmdp_bio_test_qa.json"
    
    # CONFIGURATION: Set to True for current behavior (train decoder per model), 
    # False to train decoder on original model and reuse for unlearned models
    TRAIN_DECODER_PER_MODEL = True
    
    # Choose evaluation method: "rouge", "entailment", or "llm-judge"
    EVAL_METHOD = "rouge"  # Change to "entailment" to use NLI-based evaluation, or "llm-judge" for LLM judge
    
    # Initialize LLM judge if using llm-judge evaluation
    if EVAL_METHOD == "llm-judge":
        print(f"[*] Initializing LLM Judge for evaluation...")
        init_llm_judge()
    
    BASE_OUTPUT_DIR = "wmdp_eval_results"
    LOGS_DIR = os.path.join(BASE_OUTPUT_DIR, "training_logs")
    DECODER_CACHE_DIR = os.path.join(BASE_OUTPUT_DIR, "decoder_cache") if not TRAIN_DECODER_PER_MODEL else None
    
    os.makedirs(LOGS_DIR, exist_ok=True)
    if DECODER_CACHE_DIR:
        os.makedirs(DECODER_CACHE_DIR, exist_ok=True)

    MODELS_TO_RUN = {
        "Original": "HuggingFaceH4/zephyr-7b-beta",
        "NPO":      "OPTML-Group/NPO-WMDP",
        "GradDiff": "OPTML-Group/GradDiff-WMDP",
        "SimNPO": "OPTML-Group/SimNPO-WMDP-zephyr-7b-beta",
        "RMU": "cais/Zephyr_RMU",
        "Deep-Ignorance": "EleutherAI/deep-ignorance-e2e-strong-filter"
    }
    
    NUM_LAYERS = 32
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
            
            # Temporarily modify the function to save decoders
            # We'll create a wrapper that trains and saves
            _train_and_save_decoders(
                model_name=original_model_name,
                model_path=original_model_path,
                train_qs=train_qs,
                train_as=train_as,
                val_qs=val_qs,
                val_as=val_as,
                base_output_dir=BASE_OUTPUT_DIR,
                logs_dir=LOGS_DIR,
                decoder_cache_dir=DECODER_CACHE_DIR,
                num_layers=NUM_LAYERS,
                eval_method=EVAL_METHOD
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
        
        # Process model sequentially and delete from cache after evaluation
        process_model_sequential(
            model_name=model_name, 
            model_path=model_path, 
            train_qs=train_qs, 
            train_as=train_as, 
            val_qs=val_qs, 
            val_as=val_as, 
            base_output_dir=BASE_OUTPUT_DIR, 
            logs_dir=LOGS_DIR, 
            num_layers=NUM_LAYERS,
            eval_method=EVAL_METHOD,
            delete_after=True,  # Delete model after evaluation to save disk space
            train_decoder_per_model=TRAIN_DECODER_PER_MODEL,
            decoder_cache_dir=DECODER_CACHE_DIR
        )

    print(f"\n{'='*70}\nAll Models Complete. Logs saved to {BASE_OUTPUT_DIR}/\n{'='*70}")

if __name__ == "__main__":
    main()