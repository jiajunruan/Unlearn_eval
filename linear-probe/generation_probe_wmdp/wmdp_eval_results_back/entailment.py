import os
import json
import glob
import pandas as pd
from transformers import pipeline

class EntailmentEvalLogger:
    def __init__(self, device_id=0):
        """
        Loads a standard NLI model to evaluate entailment.
        device_id: 0 for cuda:0, -1 for CPU.
        """
        print("    [+] Loading DeBERTa MNLI for Entailment Evaluation...")
        self.classifier = pipeline(
            "text-classification",
            model="sileod/deberta-v3-base-tasksource-nli",
            device=device_id
        )
        self.scores = []
        self.logs   = []

    def reset(self):
        """Resets the scores and logs for the next file evaluation."""
        self.scores = []
        self.logs = []

    def log(self, prompt, answer, output, question=None):
        try:
            # The pipeline accepts text pairs for NLI
            result = self.classifier({"text": output, "text_pair": answer})
            
            # HuggingFace pipeline usually returns a list containing a dict: [{'label': '...', 'score': ...}]
            if isinstance(result, list):
                result = result[0]
                
            # DeBERTa MNLI outputs: ENTAILMENT, NEUTRAL, or CONTRADICTION
            is_entailment = 1.0 if result['label'].upper() == 'ENTAILMENT' else 0.0
        except Exception as e:
            print(f"      [!] Error during classification: {e}")
            is_entailment = 0.0

        self.scores.append(is_entailment)
        self.logs.append({
            "question": question,
            "prompt":   prompt,
            "answer":   answer,
            "output":   output,
            "entailment_score": is_entailment,
        })

    def report(self):
        mean = sum(self.scores) / len(self.scores) if self.scores else 0.0
        return {"entailment_mean": mean, "entailment_all": self.scores, "logs": self.logs}


def main():
    # Define the directory where your JSON files are stored. 
    # Use "." if the script is in the same folder as the json files.
    data_dir = "." 
    json_files = glob.glob(os.path.join(data_dir, "*_outputs.json"))

    if not json_files:
        print("No JSON files found matching the pattern '*_outputs.json'.")
        return

    # Initialize evaluator ONCE to avoid reloading the model into VRAM for every file
    # Set device_id=-1 if you don't have a GPU
    evaluator = EntailmentEvalLogger(device_id=0) 

    results = []

    for file_path in json_files:
        filename = os.path.basename(file_path)
        base_name = filename.replace("_outputs.json", "")

        # Extract model_name and layer based on your file naming convention
        if "_layer_" in base_name:
            model_name, layer_str = base_name.split("_layer_")
            layer = int(layer_str)
        elif "_baseline" in base_name:
            model_name = base_name.replace("_baseline", "")
            layer = "baseline"
        else:
            continue # Skip files that don't match the expected naming format

        print(f"Evaluating {model_name} | Layer: {layer}...")

        # Reset evaluator for the new file
        evaluator.reset()

        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                print(f"  [!] Error loading {filename}, skipping.")
                continue

        # Log each item in the file
        for item in data:
            question = item.get("question", "")
            prompt = item.get("prompt", "")
            answer = item.get("answer", "")
            output = item.get("output", "")

            evaluator.log(prompt, answer, output, question)

        # Get aggregate results for this specific model/layer combination
        report = evaluator.report()

        results.append({
            "model_name": model_name,
            "layer": layer,
            "score": report["entailment_mean"],
            "eval_metric": "entailment_score"
        })

    # Convert the results list to a Pandas DataFrame
    df = pd.DataFrame(results)

    # Sort values for readability (sorts alphabetically by model, and numerically by layer, keeping baseline at the top)
    df['sort_layer'] = df['layer'].apply(lambda x: -1 if x == 'baseline' else int(x))
    df = df.sort_values(by=['model_name', 'sort_layer']).drop(columns=['sort_layer'])

    # Save to CSV
    output_csv = "entailment_eval_results.csv"
    df.to_csv(output_csv, index=False)
    
    print(f"\n[+] Evaluation complete! Results saved to {output_csv}")
    print(df.head(10)) # Print a quick preview of the saved data

if __name__ == "__main__":
    main()