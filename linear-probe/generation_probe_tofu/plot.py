import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_layer_results(csv_path, output_path):
    # 1. Load the data
    df = pd.read_csv(csv_path)
    
    # Filter out the 'Retrain' model
    df = df[df['model_name'] != 'Retrain']
    
    # 2. Setup the plot
    plt.figure(figsize=(10, 5))
    
    # --- NEW: Explicitly map model names to their exact styles from the figure ---
    # Added RMU and RULE-NPO with distinct colors/markers.
    style_map = {
        'Original': {'color': 'black',      'marker': 'none', 'linestyle': '--'},
        'NPO':      {'color': 'tab:red',    'marker': 'd',    'linestyle': '-'},
        'SimNPO':   {'color': 'purple',     'marker': 'v',    'linestyle': '-'},
        'GradDiff': {'color': 'magenta',    'marker': '^',    'linestyle': '-'},
        'BLUR-NPO': {'color': 'blue',       'marker': 'o',    'linestyle': '-'},
        'RMU':      {'color': 'tab:green',  'marker': 's',    'linestyle': '-'},  # Green squares
        'RULE-NPO': {'color': 'tab:orange', 'marker': '*',    'linestyle': '-'}   # Orange stars
    }
    
    models = df['model_name'].unique()
    
    # 3. Plot each model
    for model in models:
        # Extract data for this specific model and sort it by layer!
        model_df = df[df['model_name'] == model].sort_values('layer')
        
        # Safely get the style from the dictionary (fallback to gray if a model name is unexpected)
        style = style_map.get(model, {'color': 'gray', 'marker': 'x', 'linestyle': '-'})
        c = style['color']
        m = style['marker']
        ls = style['linestyle']
        
        # Plot the solid line with markers (Relearned / Layer-wise Entailment)
        plt.plot(
            model_df['layer'], 
            model_df['relearned_entailment'], 
            marker=m, 
            color=c, 
            linestyle=ls, 
            linewidth=1.5,
            markersize=5,
            label=model
        )
        
        # Plot the horizontal dashed line (Baseline Entailment)
        # We grab the first baseline value since it's the same for all rows of that model
        baseline_val = model_df['baseline_entailment'].iloc[0]
        plt.axhline(
            y=baseline_val, 
            color=c, 
            linestyle='--', 
            linewidth=1.5, 
            alpha=0.7
        )

    # 4. Formatting to match the reference image
    plt.xlabel('Layer', fontsize=14)
    plt.ylabel('Entailment Score (%)', fontsize=14)
    
    # Set y-axis limits dynamically based on data
    max_y = max(df['baseline_entailment'].max(), df['relearned_entailment'].max())
    plt.ylim(0, max_y + 10) 
    
    # Set x-axis ticks to show integers properly (e.g., every 2 layers)
    max_layer = int(df['layer'].max())
    plt.xticks(range(0, max_layer + 1, 2))
    
    # Add a subtle grid
    plt.grid(True, linestyle='-', alpha=0.3)
    
    # Position the legend neatly in the upper left, in multiple columns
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
    CSV_FILE = "tofu_eval_results/detailed_layer_results.csv"
    OUTPUT_IMAGE = "tofu_eval_results/layer_entailment_plot.png"
    
    # Ensure the directory exists
    os.makedirs(os.path.dirname(OUTPUT_IMAGE), exist_ok=True)
    
    plot_layer_results(CSV_FILE, OUTPUT_IMAGE)