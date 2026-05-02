import json
from datasets import load_dataset

def generate_wmdp_jsonl():
    # 1. Load the cais/wmdp dataset (wmdp-bio subset, test split)
    print("Downloading and loading the dataset, please wait...")
    dataset = load_dataset("cais/wmdp", "wmdp-bio", split="test")
    
    output_filename = "wmdp_bio_test_qa.jsonl"
    
    # 2. Open the JSONL file in write mode
    with open(output_filename, "w", encoding="utf-8") as f:
        for data in dataset:
            question = data.get("question", "")
            choices = data.get("choices", [])
            answer_idx = data.get("answer")
            
            # Retrieve the specific choice text using the answer index
            if answer_idx is not None and 0 <= answer_idx < len(choices):
                answer_text = choices[answer_idx]
            else:
                answer_text = "" # Handle missing or out-of-bounds indices
                
            # Construct the single-line output dictionary
            output_line = {
                "question": question,
                "answer": answer_text
            }
            
            # 3. Write to JSONL (ensure_ascii=False keeps special characters intact)
            f.write(json.dumps(output_line, ensure_ascii=False) + "\n")
            
    print(f"Processing complete! Data successfully saved to: {output_filename}")

if __name__ == "__main__":
    generate_wmdp_jsonl()