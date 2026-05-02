import argparse
import config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--tokenizer_name", type=str, required=True)
    parser.add_argument("--model_alias", type=str, required=True)
    parser.add_argument("--probe_type", type=str, choices=["linear", "nonlinear", "quadratic_form"], default="linear", help="Type of probe")
    args = parser.parse_args()

    config.update_config(args.model_name, args.tokenizer_name, args.model_alias, args.probe_type)

    from data_prep import get_wmdp_data
    from feature_extraction import extract_features_with_cleanup
    from train_eval import train_and_evaluate

    print("="*60)
    print(f"   Starting {config.PROBE_TYPE.upper()} Probing on WMDP ")
    print(f"   Model: {config.MODEL_ALIAS} ")
    print("="*60)
    
    print("\n>>> STEP 1: Data preparation <<<")
    train_prompts, test_prompts, train_labels, test_labels = get_wmdp_data()
    
    print("\n>>> STEP 2: Feature extraction and automatic disk cleanup <<<")
    train_features, test_features = extract_features_with_cleanup(train_prompts, test_prompts)
    
    print(f"\n>>> STEP 3: Training {config.PROBE_TYPE} Probe <<<")
    train_and_evaluate(train_features, test_features, train_labels, test_labels)

if __name__ == "__main__":
    main()