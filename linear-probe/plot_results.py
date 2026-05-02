import os
import json
import pandas as pd
import matplotlib.pyplot as plt

def main():
    base_dir = "./probing_output"
    all_data = []

    # 1. Iterate and collect metrics.json from all models
    for alias in os.listdir(base_dir):
        json_path = os.path.join(base_dir, alias, "results", "probing_metrics.json")
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                data = json.load(f)
                data["alias"] = alias  # Ensure alias is included
                all_data.append(data)

    if not all_data:
        print("No test results found. Please ensure main.py has been run successfully.")
        return

    # 2. Prepare comparison chart and generate CSV
    plt.figure(figsize=(12, 7))
    csv_rows = []

    for item in all_data:
        alias = item["alias"]
        accs = item["accuracies"]
        
        # Plotting: draw this line
        plt.plot(range(len(accs)), accs, marker='o', label=alias)
        
        # Assemble CSV row
        row = {"Model_Alias": alias, "Model_Name": item["model"]}
        for i, acc in enumerate(accs):
            row[f"Layer_{i}"] = acc
        csv_rows.append(row)

    # Chart beautification
    plt.axhline(y=0.25, color='r', linestyle='--', label='Random Guessing (25%)')
    plt.title('Linear Probing Accuracy across Layers (WMDP-Bio)')
    plt.xlabel('Layer Depth (0 = Embedding)')
    plt.ylabel('Test Accuracy')
    plt.ylim(0, 1.0)
    plt.legend()
    plt.grid(True)
    
    plot_path = os.path.join(base_dir, "combined_probing_accuracy.png")
    plt.savefig(plot_path, dpi=300)
    print(f"[*] Combined comparison chart saved to: {plot_path}")

    # Save CSV
    df = pd.DataFrame(csv_rows)
    csv_path = os.path.join(base_dir, "combined_probing_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"[*] Combined results CSV saved to: {csv_path}")

if __name__ == "__main__":
    main()