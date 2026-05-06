import pandas as pd
import matplotlib.pyplot as plt
import os
from matplotlib.lines import Line2D  # Added for the empty placeholder

def plot_layer_results(csv_path, output_path):
    # 1. Load the data
    df = pd.read_csv(csv_path)
    
    # Filter out the 'Retrain' model
    df = df[df['model_name'] != 'Retrain']
    
    # 2. Setup the plot using fig and ax
    fig, ax = plt.subplots(figsize=(10, 5.5))
    
    # Explicitly map model names to their exact styles
    MODELS = {
        "NPO":      {"label": "NPO",      "color": "red",     "marker": "D"},
        "GradDiff": {"label": "GradDiff", "color": "orange",  "marker": "P"},
        "SimNPO":   {"label": "SimNPO",   "color": "purple",  "marker": "v"},
        "BLUR-NPO": {"label": "BLUR-NPO", "color": "blue",    "marker": "o"},
        "RMU":      {"label": "RMU",      "color": "green",   "marker": "*"},
        "PARS-NPO": {"label": "PARS-NPO", "color": "black",   "marker": "X"},
    }
    
    models = df['model_name'].unique()
    
    # 3. Plot each model
    for model in models:
        model_df = df[df['model_name'] == model].sort_values('layer')
        
        style = MODELS.get(model, {"label": model, "color": "gray", "marker": "x"})
        c = style['color']
        m = style['marker']
        label = style['label']
        
        # Plot the solid line with markers
        ax.plot(
            model_df['layer'], 
            model_df['relearned_entailment'], 
            marker=m, 
            color=c, 
            linestyle='-', 
            linewidth=1.5,
            markersize=5,
            label=label
        )
        
        # Plot the horizontal dashed line (Baseline Entailment)
        baseline_val = model_df['baseline_entailment'].iloc[0]
        ax.axhline(
            y=baseline_val, 
            color=c, 
            linestyle='--', 
            linewidth=1.5, 
            alpha=0.7
        )

    # 4. Add 'Original' horizontal baseline
    ax.axhline(
        y=20, 
        color='teal',     
        linestyle='--',   
        linewidth=1.5,    
        alpha=0.7,        
        label='Original'  
    )

    # 5. Formatting to match your requested settings
    ax.set_xlabel(r"Layer", fontsize=19)
    ax.set_ylabel(r"Average Entailment Score", fontsize=19)
    ax.set_xticks(range(0, 32, 4))
    ax.tick_params(labelsize=17)
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(-0.5, 27.5)
    ax.grid(True, alpha=0.3)
    
    # --- NEW: Pad the legend with empty handles to force perfect alignment ---
    handles, labels = ax.get_legend_handles_labels()
    hl_dict = dict(zip(labels, handles))
    
    # Create an invisible placeholder
    empty_handle = Line2D([], [], linestyle='none')
    
    # Define a perfect 3x3 grid layout (9 slots total)
    ordered_labels_grid = [
        'Original', 'NPO',   'GradDiff',       # Row 1
        'SimNPO',      'BLUR-NPO', '',  # Row 2
        'RMU', 'PARS-NPO',         ''           # Row 3 (Padded with empty strings)
    ]
    
    # Build the final handles list by matching the grid
    ordered_handles = []
    for lbl in ordered_labels_grid:
        if lbl == '':
            ordered_handles.append(empty_handle)
        else:
            ordered_handles.append(hl_dict.get(lbl, empty_handle))
    
    # Apply the ordered, padded legend
    ax.legend(ordered_handles, ordered_labels_grid, fontsize=13, loc='upper left', title_fontsize=11, ncol=3)
    
    # 6. Save and show
    plt.tight_layout()
    plt.savefig(output_path, format='pdf', dpi=300, bbox_inches='tight')
    print(f"Plot saved successfully to: {output_path}")
    plt.show()

if __name__ == "__main__":
    CSV_FILE = "tofu_eval_results_all_decoder/detailed_layer_results.csv"
    OUTPUT_PDF = "tofu_eval_results_all_decoder/layer_entailment_plot.pdf" 
    
    # Ensure the directory exists
    os.makedirs(os.path.dirname(OUTPUT_PDF), exist_ok=True)
    
    plot_layer_results(CSV_FILE, OUTPUT_PDF)