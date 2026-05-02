import os
import json
import pandas as pd
import matplotlib.pyplot as plt

def main():
    base_dir = "./probing_output"
    all_data = []

    for alias in os.listdir(base_dir):
        json_path = os.path.join(base_dir, alias, "results", "probing_metrics.json")
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                data = json.load(f)
                data["alias"] = alias
                all_data.append(data)

    if not all_data: return

    plt.figure(figsize=(12, 7))
    csv_rows = []

    for item in all_data:
        alias = item["alias"]
        accs = item["accuracies"]
        plt.plot(range(len(accs)), accs, marker='o', label=alias)
        
        row = {"Model_Alias": alias, "Model_Name": item["model"]}
        for i, acc in enumerate(accs):
            row[f"Layer_{i}"] = acc
        csv_rows.append(row)

    # Binary classification random guessing probability is 50%
    plt.axhline(y=0.50, color='r', linestyle='--', label='Random Guessing (50%)')
    plt.title('Forget vs Retain Linear Probing Accuracy across Layers')
    plt.xlabel('Layer Depth (0 = Embedding)')
    plt.ylabel('Test Accuracy (Binary Classification)')
    plt.ylim(0, 1.0)
    plt.legend()
    plt.grid(True)
    
    plot_path = os.path.join(base_dir, "binary_probing_accuracy.png")
    plt.savefig(plot_path, dpi=300)
    
    df = pd.DataFrame(csv_rows)
    df.to_csv(os.path.join(base_dir, "binary_probing_results.csv"), index=False)

if __name__ == "__main__":
    main()