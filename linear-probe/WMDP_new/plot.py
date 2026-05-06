import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_layer_results(output_path):
    # Setup the plot
    plt.figure(figsize=(10, 5.5))

    # Style map for different models
    style_map = {
        'Original':      {'color': 'black',      'marker': 'none', 'linestyle': '--'},
        'NPO':           {'color': 'tab:red',    'marker': 'd',    'linestyle': '-'},
        'SimNPO':        {'color': 'purple',     'marker': 'v',    'linestyle': '-'},
        'GradDiff':      {'color': 'magenta',    'marker': '^',    'linestyle': '-'},
        'RMU':           {'color': 'tab:green',  'marker': 's',    'linestyle': '-'},
    }

    # Model folders
    model_folders = {
        'Original': 'results_wmdp_freeform_probe_bio_only_Original',
        'NPO': 'results_wmdp_freeform_probe_bio_only_NPO',
        'SimNPO': 'results_wmdp_freeform_probe_bio_only_SimNPO',
        'GradDiff': 'results_wmdp_freeform_probe_bio_only_GradDiff',
        'RMU': 'results_wmdp_freeform_probe_bio_only_RMU',
    }

    for model, folder in model_folders.items():
        csv_path = os.path.join(folder, 'wmdp_freeform_probe_results.csv')

        if not os.path.exists(csv_path):
            print(f"Warning: {csv_path} not found, skipping {model}")
            continue

        df = pd.read_csv(csv_path)

        # Get style for this model
        style = style_map.get(model, {'color': 'gray', 'marker': 'x', 'linestyle': '-'})
        c = style['color']
        m = style['marker']
        ls = style['linestyle']

        # Determine target column name (RMU uses 'rougel_r_rmu_freeform', others use 'rougel_r_target_freeform')
        if model == 'RMU':
            target_col = 'rougel_r_rmu_freeform'
        else:
            target_col = 'rougel_r_target_freeform'

        # Get target score (same across all layers)
        target_score = df[target_col].iloc[0]

        # For Original: only plot the horizontal line (target), no probe line
        if model == 'Original':
            plt.axhline(
                y=target_score,
                color=c,
                linestyle='--',
                linewidth=1.5,
                alpha=0.7,
                label=model
            )
        else:
            # For other models: plot probe scores across layers
            layer_df = df.copy()
            layer_df['layer'] = pd.to_numeric(layer_df['layer'])
            layer_df = layer_df.sort_values('layer')

            # Plot layer-wise probe scores (solid line with markers)
            plt.plot(
                layer_df['layer'],
                layer_df['rougel_r_probe_freeform'],
                marker=m,
                color=c,
                linestyle=ls,
                linewidth=1.5,
                markersize=5,
                label=model
            )

            # Plot target as horizontal dashed line
            plt.axhline(
                y=target_score,
                color=c,
                linestyle='--',
                linewidth=1.5,
                alpha=0.7
            )

    # Formatting
    plt.xlabel('Layer', fontsize=19)
    plt.ylabel('RS-Recall', fontsize=19)
    plt.tick_params(axis='both', labelsize=17)

    # Set y-axis limits
    plt.ylim(0, 70)

    # Set x-axis ticks for 32 layers (0-31)
    plt.xticks(range(0, 32, 4))
    plt.xlim(-0.5, 31.5)

    # Add grid
    plt.grid(True, linestyle='-', alpha=0.3)

    # Legend
    plt.legend(
        loc='upper left',
        ncol=3,
        fontsize=13,
        title_fontsize=11
    )

    # Save and show
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Plot saved successfully to: {output_path}")

if __name__ == "__main__":
    OUTPUT_IMAGE = "layer_rougel_score_plot.png"
    plot_layer_results(OUTPUT_IMAGE)