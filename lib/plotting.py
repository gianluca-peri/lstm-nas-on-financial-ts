"""
All the plots. The style shared by the paper figures (borders, grid, lines, figure geometry) is defined once here.
"""

import os
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

# Style of the paper figures (readable when an image is scaled to the width of a page)
BORDER_WIDTH = 2.5
GRID_STYLE = {'color': '0.6', 'linewidth': 1.2}
LINE_STYLE = {'linewidth': 3, 'markersize': 10, 'markeredgecolor': 'black', 'markeredgewidth': 1}

# Geometry of the confidence figures with 3 subplots per row, in inches (the spaces between subplots include tick and axis labels)
CONFIDENCE_FIGURE_GEOMETRY = {
    'figure_width': 16,
    'left_margin': 2.0, 'right_margin': 0.25, 'top_margin': 0.15, 'bottom_margin': 1.1,
    'subplot_w_space': 2.3, 'subplot_h_space': 1.1,
    'subplot_aspect': 0.75, # height / width
}
ZOOM_SUBPLOT_WIDTH, ZOOM_SUBPLOT_HEIGHT = 4.2, 4.4 # in inches

def style_borders(ax, which='major'):
    """
    Takes a subplot, sets the grid, ticks and borders of the paper figures (which: the ticks they apply to, 'major' or 'both').
    """
    ax.grid(which=which, **GRID_STYLE)
    ax.set_axisbelow(True)
    ax.tick_params(which=which, width=BORDER_WIDTH, length=7, color='black')
    for spine in ax.spines.values():
        spine.set_linewidth(BORDER_WIDTH)
        spine.set_color('black')

# Single training run (data_analysis.py)
#----------------------------------------------------------------------------------------------

def plot_loss_curves(train_losses, val_losses, data_analysis_results_folder_path):
    """
    Takes the training and validation losses, saves their plot in the given folder.
    """
    plt.rcParams['font.size'] = 16

    # The 0 elements are the epochs after early stopping
    train_losses = train_losses[train_losses != 0]
    val_losses = val_losses[val_losses != 0]

    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid()
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.savefig(os.path.join(data_analysis_results_folder_path, 'loss_curves.png'))
    plt.clf()

def plot_eigenvalue_histogram(params, param_filters, title, save_path, label_prefix=""):
    """
    Takes the (name, parameter) pairs of a spectral cell, saves in save_path the histogram of |value|
    of every parameter whose name contains one of param_filters (one histogram per parameter, overlapped).
    """
    for name, param in params:
        for filter_name in param_filters:
            if filter_name in name:
                plt.hist(np.abs(param.detach().cpu().numpy()), bins=50, alpha=0.5, label=f"{label_prefix}{name}")

    plt.title(title)
    plt.xlabel('|Value|')
    plt.ylabel('Frequency')
    if len(param_filters) > 1:
        plt.legend()
    plt.savefig(save_path)
    plt.clf()

def plot_spectral_cells_eigenvalues(cells, eigenvalue_params, output_folder):
    """
    Takes the spectral cells of a model (one per layer), saves in output_folder, for each cell, the histogram of all its eigenvalues
    and one for each entry of eigenvalue_params (name -> (title, filename)). With more than one layer, titles and files get the layer number.
    """
    for layer_idx, cell in enumerate(cells, 1):
        title_prefix, file_prefix = ('', '') if len(cells) == 1 else (f'Layer {layer_idx} ', f'layer_{layer_idx}_')
        plot_eigenvalue_histogram(cell.named_parameters(), eigenvalue_params.keys(), f'{title_prefix}Spectral Model Eigenvalues Distribution',
                                  os.path.join(output_folder, f'{file_prefix}eigenvalues_distribution.png'), title_prefix)
        for param_name, (title, filename) in eigenvalue_params.items():
            plot_eigenvalue_histogram(cell.named_parameters(), [param_name], f'{title_prefix}{title}', os.path.join(output_folder, f'{file_prefix}{filename}'))

# Architecture of the spectral models (global_architecture_test.py)
#----------------------------------------------------------------------------------------------

def get_layer_colors(number_of_layers, single_layer_color, multi_layer_colors):
    """
    Takes the number of layers of a model, returns the list of their colors.
    """
    return [single_layer_color] if number_of_layers == 1 else multi_layer_colors[:number_of_layers]

def plot_architecture_panel(ax, values, runs, number_of_bins, colors):
    """
    Takes a subplot and the values of a model (one array (runs, hidden neurons) per layer), draws for each layer the histogram
    of the number of hidden neurons per bin: mean over the runs as bars, sem as error bars, log scale.
    """
    # Same bins for all runs and layers, from 0 to the largest value
    bins = np.linspace(0, max(layer_values.max() for layer_values in values), number_of_bins + 1)
    centers, width = (bins[:-1] + bins[1:]) / 2, bins[1] - bins[0]
    for layer, (layer_values, color) in enumerate(zip(values, colors)):
        counts = np.array([np.histogram(run_values, bins=bins)[0] for run_values in layer_values])
        mean_counts = counts.mean(axis=0)
        sem_counts = counts.std(axis=0, ddof=1) / np.sqrt(runs)
        ax.bar(centers, mean_counts, width=width, color=color, alpha=0.6 if len(values) > 1 else 1, edgecolor='black', linewidth=0.6)
        # Error bars on non empty bins only, shifted per layer so they do not overlap
        shown = mean_counts > 0
        offset = (layer - (len(values) - 1) / 2) * width / 3
        ax.errorbar(centers[shown] + offset, mean_counts[shown], yerr=sem_counts[shown], fmt='none', ecolor=0.6 * np.array(to_rgb(color)), elinewidth=1.2, capsize=2)
    # Bottom just below the smallest non zero mean (one neuron in one run)
    ax.set_yscale('log')
    ax.set_ylim(bottom=0.5 / runs)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    style_borders(ax)

def get_layer_legend_handles(quantities, quantity, model_labels, single_layer_color, multi_layer_colors):
    """
    Returns the legend entries: one per single layer model, one per layer of each multi-layer model.
    """
    handles = []
    for model_name, model_label in model_labels.items():
        number_of_layers = next((len(q[quantity]) for (_, m), q in quantities.items() if m == model_name), None)
        if number_of_layers is None:
            continue
        colors = get_layer_colors(number_of_layers, single_layer_color, multi_layer_colors)
        if number_of_layers == 1:
            handles.append(Patch(facecolor=colors[0], edgecolor='black', label=model_label))
        else:
            handles += [Patch(facecolor=color, edgecolor='black', alpha=0.6, label=f'{model_label}, layer {layer + 1}') for layer, color in enumerate(colors)]
    return handles

def plot_architecture_histograms(quantities, quantity, xlabel, output_path, model_labels, number_of_bins, single_layer_color, multi_layer_colors):
    """
    Takes the dict (future window, model) -> output of load_eigenvalues_and_relevances and the quantity to plot
    ('eigenvalues' or 'relevances'), saves in output_path the grid of histograms (rows: future windows, columns: models).
    model_labels maps the model folder names to the column titles.
    """
    future_windows = sorted({future_window for future_window, _ in quantities})
    fig, axes = plt.subplots(len(future_windows), len(model_labels), figsize=(8 * len(model_labels), 4.4 * len(future_windows)), squeeze=False)

    for row, future_window in zip(axes, future_windows):
        for ax, model_name in zip(row, model_labels):
            q = quantities.get((future_window, model_name))
            if q is None:
                ax.set_axis_off()
                continue
            colors = get_layer_colors(len(q[quantity]), single_layer_color, multi_layer_colors)
            plot_architecture_panel(ax, q[quantity], q['runs'], number_of_bins, colors)
        row[0].set_ylabel('# hidden neurons')
        row[0].annotate(f'$k = {future_window}$', xy=(0, 0.5), xycoords='axes fraction', xytext=(-135, 0), textcoords='offset points', rotation=90, va='center', ha='center', fontsize=36)

    for ax, model_label in zip(axes[0], model_labels.values()):
        ax.set_title(model_label, fontsize=34, pad=15)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(rect=(0.04, 0.04, 1, 1), h_pad=2.5, w_pad=2.5)

    # One legend for the whole figure, centered on the panels
    handles = get_layer_legend_handles(quantities, quantity, model_labels, single_layer_color, multi_layer_colors)
    center = (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1) / 2
    legend = fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(center, 0.03), ncol=len(handles), handlelength=1.5, columnspacing=1.2, fancybox=False, edgecolor='black', framealpha=1)
    legend.get_frame().set_linewidth(BORDER_WIDTH)

    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot to {output_path}")

# Confidence test (global_confidence_test.py)
#----------------------------------------------------------------------------------------------

def style_axis(ax):
    """
    Takes a subplot, sets its y ticks, grid and borders (also on the minor ticks, used for the thresholds).
    """
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    style_borders(ax, which='both')
    ax.tick_params(which='minor', length=4)

def make_confidence_figure(rows):
    """
    Takes the number of rows, returns (fig, axes) with rows x 3 subplots, with the geometry of CONFIDENCE_FIGURE_GEOMETRY.
    """
    g = CONFIDENCE_FIGURE_GEOMETRY
    subplot_width = (g['figure_width'] - g['left_margin'] - g['right_margin'] - 2 * g['subplot_w_space']) / 3
    subplot_height = g['subplot_aspect'] * subplot_width
    figure_height = g['top_margin'] + rows * subplot_height + (rows - 1) * g['subplot_h_space'] + g['bottom_margin']
    fig, axes = plt.subplots(rows, 3, figsize=(g['figure_width'], figure_height), squeeze=False)
    fig.subplots_adjust(left=g['left_margin'] / g['figure_width'], right=1 - g['right_margin'] / g['figure_width'],
                        bottom=g['bottom_margin'] / figure_height, top=1 - g['top_margin'] / figure_height,
                        wspace=g['subplot_w_space'] / subplot_width, hspace=g['subplot_h_space'] / subplot_height)
    return fig, axes

def add_models_legend(fig, styles):
    """
    Adds to the bottom of the figure one legend with the models of styles.
    """
    handles = [Line2D([], [], color=style['color'], marker=style['marker'], label=style['label'], **LINE_STYLE) for style in styles.values()]
    legend = fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0), ncol=len(handles), fancybox=False, edgecolor='black', framealpha=1, handlelength=2.5, columnspacing=1.5)
    legend.get_frame().set_linewidth(BORDER_WIDTH)

def plot_future_window(axes, window_statistics, styles, confidence_thresholds):
    """
    Takes a row of 3 subplots and the statistics of the models of one future window, plots selective accuracy vs threshold,
    coverage vs threshold and selective accuracy vs coverage. Mean over the runs, with the sem as shaded area (first two)
    or error bars (third).
    """
    ax_acc, ax_cov, ax_tradeoff = axes
    for model_name, style in styles.items():
        if model_name not in window_statistics:
            continue
        s = window_statistics[model_name]
        model_line_style = {'color': style['color'], 'marker': style['marker'], **LINE_STYLE}
        ax_acc.plot(confidence_thresholds, s['mean_accuracies'], **model_line_style)
        ax_cov.plot(confidence_thresholds, s['mean_coverages'], **model_line_style)
        ax_tradeoff.errorbar(s['mean_coverages'], s['mean_accuracies'], xerr=s['sem_coverages'], yerr=s['sem_accuracies'], capsize=4, capthick=1.5, elinewidth=1.5, **model_line_style)
        ax_acc.fill_between(confidence_thresholds, s['mean_accuracies'] - s['sem_accuracies'], s['mean_accuracies'] + s['sem_accuracies'], color=style['color'], alpha=0.25, linewidth=0)
        ax_cov.fill_between(confidence_thresholds, s['mean_coverages'] - s['sem_coverages'], s['mean_coverages'] + s['sem_coverages'], color=style['color'], alpha=0.25, linewidth=0)

    ax_acc.set(xlabel=r'Confidence threshold $\tau$', ylabel='Selective accuracy')
    ax_cov.set(xlabel=r'Confidence threshold $\tau$', ylabel='Coverage')
    ax_tradeoff.set(xlabel='Coverage', ylabel='Selective accuracy')
    for ax in (ax_acc, ax_cov):
        # A labelled tick every two thresholds, a grid line on every threshold
        ax.set_xticks(confidence_thresholds[::2])
        ax.set_xticks(confidence_thresholds, minor=True)
    ax_tradeoff.xaxis.set_major_locator(MaxNLocator(nbins=4))
    for ax in axes:
        style_axis(ax)

def save_all_future_windows_image(statistics, styles, confidence_thresholds, output_path):
    """
    Takes the dict future window -> statistics of its models, saves in output_path one image with a row of 3 plots per future window.
    """
    fig, axes = make_confidence_figure(len(statistics))
    for row, (future_window, window_statistics) in zip(axes, statistics.items()):
        plot_future_window(row, window_statistics, styles, confidence_thresholds)
        row[0].annotate(f'$k = {future_window}$', xy=(0, 0.5), xycoords='axes fraction', xytext=(-130, 0), textcoords='offset points', rotation=90, va='center', ha='center', fontsize=28)
    # x labels only on the last row, y labels aligned in each column
    for row in axes[:-1]:
        for ax in row:
            ax.set_xlabel('')
    for column in axes.T:
        fig.align_ylabels(column)
    add_models_legend(fig, styles)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot to {output_path}")

def save_zoom_image(statistics, styles, confidence_thresholds, min_threshold, output_path):
    """
    Takes the dict future window -> statistics of its models, saves in output_path one image with the selective accuracy vs coverage
    plots of all the future windows side by side (shared y axis), only for the thresholds >= min_threshold and only for the models in styles.
    """
    selected = confidence_thresholds >= min_threshold
    fig, axes = plt.subplots(1, len(statistics), figsize=(ZOOM_SUBPLOT_WIDTH * len(statistics), ZOOM_SUBPLOT_HEIGHT), sharey=True, squeeze=False)
    for ax, (future_window, window_statistics) in zip(axes[0], statistics.items()):
        for model_name, style in styles.items():
            if model_name not in window_statistics:
                continue
            s = window_statistics[model_name]
            ax.errorbar(s['mean_coverages'][selected], s['mean_accuracies'][selected], xerr=s['sem_coverages'][selected], yerr=s['sem_accuracies'][selected],
                        capsize=4, capthick=1.5, elinewidth=1.5, color=style['color'], marker=style['marker'], **LINE_STYLE)
        ax.set_title(f'$k = {future_window}$', fontsize=26)
        ax.set_xlabel('Coverage')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        style_axis(ax)
    axes[0, 0].set_ylabel('Selective accuracy')
    fig.tight_layout(w_pad=1.5)
    add_models_legend(fig, styles)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot to {output_path}")
