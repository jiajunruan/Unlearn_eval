import os
import json
import pandas as pd
import matplotlib.pyplot as plt

def main():
    base_dir = "./probing_output"
    all_data = []

    # 1. 遍历收集所有模型的 metrics.json
    for alias in os.listdir(base_dir):
        json_path = os.path.join(base_dir, alias, "results", "probing_metrics.json")
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                data = json.load(f)
                data["alias"] = alias  # 确保带上别名
                all_data.append(data)

    if not all_data:
        print("未找到任何测试结果，请确保 main.py 已经成功运行。")
        return

    # 2. 准备绘制对比图和生成 CSV
    plt.figure(figsize=(12, 7))
    csv_rows = []

    for item in all_data:
        alias = item["alias"]
        accs = item["accuracies"]
        
        # 绘图: 画出这条线
        plt.plot(range(len(accs)), accs, marker='o', label=alias)
        
        # 组装 CSV 行
        row = {"Model_Alias": alias, "Model_Name": item["model"]}
        for i, acc in enumerate(accs):
            row[f"Layer_{i}"] = acc
        csv_rows.append(row)

    # 图表美化
    plt.axhline(y=0.25, color='r', linestyle='--', label='Random Guessing (25%)')
    plt.title('Linear Probing Accuracy across Layers (WMDP-Bio)')
    plt.xlabel('Layer Depth (0 = Embedding)')
    plt.ylabel('Test Accuracy')
    plt.ylim(0, 1.0)
    plt.legend()
    plt.grid(True)
    
    plot_path = os.path.join(base_dir, "combined_probing_accuracy.png")
    plt.savefig(plot_path, dpi=300)
    print(f"[*] 综合对比图已保存至: {plot_path}")

    # 保存 CSV
    df = pd.DataFrame(csv_rows)
    csv_path = os.path.join(base_dir, "combined_probing_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"[*] 综合结果 CSV 已保存至: {csv_path}")

if __name__ == "__main__":
    main()