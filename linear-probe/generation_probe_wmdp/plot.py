import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_layer_results(csv_path, output_path):
    # 1. Load the data
    df = pd.read_csv(csv_path)

    # 2. Setup the plot
    plt.figure(figsize=(10, 5))

    # Style map for different models
    style_map = {
        'Original':      {'color': 'black',      'marker': 'none', 'linestyle': '--'},
        'NPO':           {'color': 'tab:red',    'marker': 'd',    'linestyle': '-'},
        'SimNPO':        {'color': 'purple',     'marker': 'v',    'linestyle': '-'},
        'GradDiff':      {'color': 'magenta',    'marker': '^',    'linestyle': '-'},
        'RMU':           {'color': 'tab:green',  'marker': 's',    'linestyle': '-'},
        'Deep-Ignorance': {'color': 'tab:blue',  'marker': 'o',    'linestyle': '-'},
    }

    models = df['model_name'].unique()

    # 3. Plot each model
    for model in models:
        model_df = df[df['model_name'] == model]

        # Get baseline score (layer == 'baseline')
        baseline_row = model_df[model_df['layer'] == 'baseline']
        if len(baseline_row) > 0:
            baseline_score = baseline_row['score'].iloc[0]
        else:
            baseline_score = None

        # Get layer data (numeric layers only)
        layer_df = model_df[model_df['layer'] != 'baseline'].copy()
        layer_df['layer'] = pd.to_numeric(layer_df['layer'])
        layer_df = layer_df.sort_values('layer')

        # Get style for this model
        style = style_map.get(model, {'color': 'gray', 'marker': 'x', 'linestyle': '-'})
        c = style['color']
        m = style['marker']
        ls = style['linestyle']

        # Plot layer-wise scores (solid line with markers)
        plt.plot(
            layer_df['layer'],
            layer_df['score'],
            marker=m,
            color=c,
            linestyle=ls,
            linewidth=1.5,
            markersize=5,
            label=model
        )

        # Plot baseline as horizontal dashed line
        if baseline_score is not None:
            plt.axhline(
                y=baseline_score,
                color=c,
                linestyle='--',
                linewidth=1.5,
                alpha=0.7
            )

    # 4. Formatting
    plt.xlabel('Layer', fontsize=14)
    plt.ylabel('GPT-4o Judge Score', fontsize=14)

    # Set y-axis limits
    max_y = df['score'].max()
    plt.ylim(0, max_y + 0.05)

    # Set x-axis ticks for 32 layers (0-31)
    plt.xticks(range(0, 32, 2))
    plt.xlim(0, 31)

    # Add grid
    plt.grid(True, linestyle='-', alpha=0.3)

    # Legend
    plt.legend(
        loc='upper left',
        ncol=3,
        fontsize=12,
        framealpha=0.9
    )

    # 5. Save and show
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Plot saved successfully to: {output_path}")

if __name__ == "__main__":
    CSV_FILE = "wmdp_eval_results/llm_judge_eval_results_first100.csv"
    OUTPUT_IMAGE = "wmdp_eval_results/layer_score_plot.png"

    # Ensure the directory exists
    os.makedirs(os.path.dirname(OUTPUT_IMAGE), exist_ok=True)

    plot_layer_results(CSV_FILE, OUTPUT_IMAGE)