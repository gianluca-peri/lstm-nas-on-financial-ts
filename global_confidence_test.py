"""
This script performs a global test, with thresholding on prediction confidence, over all the trained models stored in the results folder (as in config.yaml).
The results folder contains one subfolder per prediction horizon (future_window_10, future_window_20, future_window_30, future_window_50, future_window_100),
each one containing one subfolder per model, each one containing one subfolder per training run (run0, run1, ...). The models of each future window folder are
tested on the labels of that horizon. For each run and each confidence threshold in CONFIDENCE_THRESHOLDS, it computes the accuracy and the action fraction
(the fraction of test samples for which the model made a prediction above the confidence threshold); for each model it then plots the mean over its runs and,
if there is more than one run, the standard error of the mean over the runs (shaded area in the first two plots, horizontal and vertical error bars in the
accuracy vs action fraction plot). For each future window, the results are saved as a single image with 3 plots (accuracy vs threshold, action fraction vs
threshold, accuracy vs action fraction) inside its future window folder, and a single image with all the future windows (one row each) is saved in the results folder,
together with a simpler zoomed image (global_confidence_test_zoom.png) with only the accuracy vs action fraction plots of all the future windows, side by side,
with only the thresholds from ZOOM_MIN_THRESHOLD on and without the models in ZOOM_EXCLUDED_MODELS.
The confidence and correctness of every test prediction of each run are computed only once and cached in the global_confidence_test_results folder of the run
(they are computed again only if the model of the run is newer than its cache), so the plots can be changed without testing the models again.
In the plots the quantities have the standard names of the selective classification literature: the accuracy on the predictions above the threshold is the
selective accuracy, the action fraction is the coverage, and the third plot is the accuracy-coverage curve.
"""

import os

# Do not move this, it must be placed before importing torch
os.environ['CUDA_VISIBLE_DEVICES'] = '1' # This can be changed to select a different GPU in the machine

import yaml
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch.nn.functional as F
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from lib.datasets import Dataset

# Setting the confidence thresholds for the global test
CONFIDENCE_THRESHOLDS = np.round(np.arange(0.3, 0.91, 0.1), 1)

# The zoomed image (global_confidence_test_zoom.png) shows only the selective accuracy vs coverage plots, one for each future window side by side,
# with only the thresholds from ZOOM_MIN_THRESHOLD on (and so only the coverages of these thresholds), without the models in ZOOM_EXCLUDED_MODELS
ZOOM_MIN_THRESHOLD = 0.6
ZOOM_EXCLUDED_MODELS = ['mlp']
ZOOM_SUBPLOT_WIDTH, ZOOM_SUBPLOT_HEIGHT = 4.2, 4.4 # in inches

# Future window (in time steps) of each future window folder -> future_window_class (as in config.yaml) used to select its labels
FUTURE_WINDOW_CLASSES = {10: 0, 20: 1, 30: 2, 50: 3, 100: 4}

# Name, color and marker of each model in the plots, in the order of the legend (a model folder not listed here is plotted with its folder name and a default style).
# The colors are the Okabe-Ito colorblind safe palette, and every model has also its own marker, so the curves can be told apart without relying on the color alone
MODEL_STYLES = {
    'mlp': {'label': 'MLP', 'color': '#56B4E9', 'marker': 'X'},
    'lstm': {'label': 'LSTM', 'color': '#E69F00', 'marker': 'o'},
    'multilayerlstm': {'label': '2-layer LSTM', 'color': '#D55E00', 'marker': 's'},
    'spectrallstm': {'label': 'SLSTM', 'color': '#009E73', 'marker': '^'},
    'multilayerspectrallstm': {'label': '2-layer SLSTM', 'color': '#0072B2', 'marker': 'D'},
    'deeplob': {'label': 'DeepLOB', 'color': '#CC79A7', 'marker': 'v'},
}
DEFAULT_MARKERS = ['P', '*', 'h', '<', '>', 'p']

# Style of the plots (made to be readable when the image is scaled to the width of a page)
LINE_STYLE = {'linewidth': 3, 'markersize': 10, 'markeredgecolor': 'black', 'markeredgewidth': 1}
BORDER_WIDTH = 2.5
GRID_STYLE = {'color': '0.6', 'linewidth': 1.2}

# Geometry of the figures, in inches (3 subplots per row): changing these values is the way to change the space between the subplots
FIGURE_WIDTH = 16
LEFT_MARGIN, RIGHT_MARGIN, TOP_MARGIN, BOTTOM_MARGIN = 2.0, 0.25, 0.15, 1.1
SUBPLOT_W_SPACE, SUBPLOT_H_SPACE = 2.3, 1.1 # horizontal and vertical space between the borders of two subplots (the tick labels and the axis labels are inside it)
SUBPLOT_ASPECT = 0.75 # height / width of each subplot

# Loading the config
with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

# Selecting the device to run the model on
if config['use_gpu']:
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print('Using GPU')
    else:
        raise Exception('No GPU found. Exiting.')
else:
    device = torch.device('cpu')
    print('Using CPU')

# Defining a block of function useful for this script
#----------------------------------------------------------------------------------------------

test_data = None # loaded only if some run has to be tested (all 3 test days, stacked in time as in the original DeepLOB setup)

def get_test_loader(future_window):
    """
    Returns the dataloader of the test dataset with the labels of the given future window (see lib/datasets.py).
    """
    global test_data
    if test_data is None:
        test_data = np.hstack([
            np.loadtxt(os.path.join(config['data_folder_path'], f'Test_Dst_NoAuction_DecPre_CF_{i}.txt'))
            for i in (7, 8, 9)
        ])
    dataset_test = Dataset(data=test_data, k=FUTURE_WINDOW_CLASSES[future_window], T=100)
    return torch.utils.data.DataLoader(dataset=dataset_test, batch_size=config['batch_size'], shuffle=False)

def get_run_predictions(run_path, future_window, run_label):
    """
    Returns the confidence and the correctness of every test prediction of the model of a run.
    They are cached in the global_confidence_test_results folder of the run, and computed again only if the model is newer than the cache.
    """
    model_path = os.path.join(run_path, 'training_results', 'best_val_model_pytorch')
    cache_path = os.path.join(run_path, 'global_confidence_test_results', 'predictions.npz')

    if os.path.exists(cache_path) and os.path.getmtime(cache_path) >= os.path.getmtime(model_path):
        cache = np.load(cache_path)
        return cache['confidences'], cache['correct']

    # Loading the model, moving it to the selected device and setting it to evaluation mode
    model = torch.load(model_path, weights_only=False)
    model.to(device)
    model.eval()

    # Collecting confidence and correctness of every test prediction
    confidences, correct = [], []
    with torch.no_grad():
        for inputs, targets in tqdm(get_test_loader(future_window), desc=f"Testing {run_label}"):
            inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)
            max_probs, predictions = torch.max(F.softmax(model(inputs), dim=1), 1)
            confidences.append(max_probs.cpu().numpy())
            correct.append((predictions == targets).cpu().numpy())
    confidences, correct = np.concatenate(confidences), np.concatenate(correct)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez(cache_path, confidences=confidences, correct=correct)
    return confidences, correct

def get_model_statistics(model_path, future_window, model_label):
    """
    Returns, for each threshold, the mean over the runs of the model of accuracy and action fraction and, if there is more than one run,
    their standard error of the mean (std / sqrt(number of runs)), or None if there are no trained runs.
    """
    run_accuracies, run_action_fractions = [], []
    for run_name in sorted(f for f in os.listdir(model_path) if os.path.isdir(os.path.join(model_path, f))):
        run_path = os.path.join(model_path, run_name)
        if not os.path.exists(os.path.join(run_path, 'training_results', 'best_val_model_pytorch')):
            print(f"Model not found for {model_label}/{run_name}, skipping.")
            continue
        confidences, correct = get_run_predictions(run_path, future_window, f"{model_label}/{run_name}")

        # Computing accuracy and action fraction for each threshold (accuracy is NaN if no predictions were made)
        masks = [confidences > threshold for threshold in CONFIDENCE_THRESHOLDS]
        run_accuracies.append([correct[mask].mean() if mask.any() else np.nan for mask in masks])
        run_action_fractions.append([mask.mean() for mask in masks])

    if len(run_accuracies) == 0:
        print(f"No trained runs found for {model_label}, skipping.")
        return None

    run_accuracies, run_action_fractions = np.array(run_accuracies), np.array(run_action_fractions)
    statistics = {'runs': len(run_accuracies),
                  'mean_accuracies': np.nanmean(run_accuracies, axis=0),
                  'mean_action_fractions': run_action_fractions.mean(axis=0),
                  'sem_accuracies': None, 'sem_action_fractions': None}
    if statistics['runs'] > 1:
        statistics['sem_accuracies'] = np.nanstd(run_accuracies, axis=0, ddof=1) / np.sqrt(np.sum(~np.isnan(run_accuracies), axis=0))
        statistics['sem_action_fractions'] = run_action_fractions.std(axis=0, ddof=1) / np.sqrt(statistics['runs'])
    return statistics

def plot_future_window(axes, window_statistics, styles):
    """
    Plots the statistics of all the models of a future window on a row of 3 axes (selective accuracy vs threshold, coverage vs threshold, selective accuracy vs coverage):
    mean over the runs with the standard error of the mean as shaded area (first two plots) or horizontal and vertical error bars (third plot).
    """
    ax_acc, ax_cov, ax_tradeoff = axes
    for model_name, style in styles.items():
        if model_name not in window_statistics:
            continue
        s = window_statistics[model_name]
        line_style = {'color': style['color'], 'marker': style['marker'], **LINE_STYLE}
        ax_acc.plot(CONFIDENCE_THRESHOLDS, s['mean_accuracies'], **line_style)
        ax_cov.plot(CONFIDENCE_THRESHOLDS, s['mean_action_fractions'], **line_style)
        ax_tradeoff.errorbar(s['mean_action_fractions'], s['mean_accuracies'], xerr=s['sem_action_fractions'], yerr=s['sem_accuracies'], capsize=4, capthick=1.5, elinewidth=1.5, **line_style)
        if s['runs'] > 1:
            ax_acc.fill_between(CONFIDENCE_THRESHOLDS, s['mean_accuracies'] - s['sem_accuracies'], s['mean_accuracies'] + s['sem_accuracies'], color=style['color'], alpha=0.25, linewidth=0)
            ax_cov.fill_between(CONFIDENCE_THRESHOLDS, s['mean_action_fractions'] - s['sem_action_fractions'], s['mean_action_fractions'] + s['sem_action_fractions'], color=style['color'], alpha=0.25, linewidth=0)

    ax_acc.set(xlabel=r'Confidence threshold $\tau$', ylabel='Selective accuracy')
    ax_cov.set(xlabel=r'Confidence threshold $\tau$', ylabel='Coverage')
    ax_tradeoff.set(xlabel='Coverage', ylabel='Selective accuracy')
    for ax in (ax_acc, ax_cov):
        # A labelled tick every two thresholds, and a grid line on every threshold
        ax.set_xticks(CONFIDENCE_THRESHOLDS[::2])
        ax.set_xticks(CONFIDENCE_THRESHOLDS, minor=True)
    ax_tradeoff.xaxis.set_major_locator(MaxNLocator(nbins=4))
    for ax in axes:
        style_axis(ax)

def style_axis(ax):
    """
    Sets the y ticks, the grid and the borders of a subplot.
    """
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.grid(which='both', **GRID_STYLE)
    ax.set_axisbelow(True)
    ax.tick_params(which='both', width=BORDER_WIDTH, length=7, color='black')
    ax.tick_params(which='minor', length=4)
    for spine in ax.spines.values():
        spine.set_linewidth(BORDER_WIDTH)
        spine.set_color('black')

def make_figure(rows, top_margin=TOP_MARGIN):
    """
    Creates a figure with the given number of rows of 3 subplots, with the geometry set by the constants at the top of the script.
    """
    subplot_width = (FIGURE_WIDTH - LEFT_MARGIN - RIGHT_MARGIN - 2 * SUBPLOT_W_SPACE) / 3
    subplot_height = SUBPLOT_ASPECT * subplot_width
    figure_height = top_margin + rows * subplot_height + (rows - 1) * SUBPLOT_H_SPACE + BOTTOM_MARGIN
    fig, axes = plt.subplots(rows, 3, figsize=(FIGURE_WIDTH, figure_height), squeeze=False)
    fig.subplots_adjust(left=LEFT_MARGIN / FIGURE_WIDTH, right=1 - RIGHT_MARGIN / FIGURE_WIDTH, bottom=BOTTOM_MARGIN / figure_height, top=1 - top_margin / figure_height,
                        wspace=SUBPLOT_W_SPACE / subplot_width, hspace=SUBPLOT_H_SPACE / subplot_height)
    return fig, axes

def add_legend(fig, model_names, styles, y):
    """
    Adds a single legend with the given models at the bottom of the figure (y is the position of its top, in figure fraction).
    """
    handles = [Line2D([], [], color=style['color'], marker=style['marker'], label=style['label'], **LINE_STYLE) for model_name, style in styles.items() if model_name in model_names]
    legend = fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, y), ncol=len(handles), fancybox=False, edgecolor='black', framealpha=1, handlelength=2.5, columnspacing=1.5)
    legend.get_frame().set_linewidth(BORDER_WIDTH)

#----------------------------------------------------------------------------------------------

# Setting the results folder according to config.yaml
results_folder = config['global_results_folder_path']

# Handling the case where the results folder does not exist
if not os.path.exists(results_folder):
    raise Exception(f"Results folder '{results_folder}' does not exist. Exiting.")

# Future window folders present in the results folder, sorted by horizon
window_folders = sorted((f for f in os.listdir(results_folder) if f.startswith('future_window_') and os.path.isdir(os.path.join(results_folder, f))), key=lambda f: int(f.split('_')[-1]))

# Handling the case where the results folder does not contain any future window folders
if len(window_folders) == 0:
    raise Exception(f"No future window folders found in '{results_folder}'. Exiting.")

# Computing (or loading from the caches) the statistics of every model of every future window
statistics = {}
for window_folder in window_folders:
    window_path = os.path.join(results_folder, window_folder)
    future_window = int(window_folder.split('_')[-1])
    window_statistics = {}
    for model_name in sorted(f for f in os.listdir(window_path) if os.path.isdir(os.path.join(window_path, f))):
        s = get_model_statistics(os.path.join(window_path, model_name), future_window, f"{window_folder}/{model_name}")
        if s is not None:
            window_statistics[model_name] = s
            print(f"{window_folder}/{model_name}: {s['runs']} runs, accuracy at threshold {CONFIDENCE_THRESHOLDS[0]}: {s['mean_accuracies'][0]:.4f}" + (f" +- {s['sem_accuracies'][0]:.4f} (sem)" if s['runs'] > 1 else ""))
    if len(window_statistics) == 0:
        print(f"No trained models found in '{window_path}', skipping.")
        continue
    statistics[future_window] = window_statistics

if len(statistics) == 0:
    raise Exception(f"No trained models found in '{results_folder}'. Exiting.")

# Every model has the same name, color and marker in all the plots: the ones of MODEL_STYLES, in its order, then the unlisted models with a default style
all_models = sorted({model_name for window_statistics in statistics.values() for model_name in window_statistics})
styles = {model_name: style for model_name, style in MODEL_STYLES.items() if model_name in all_models}
for i, model_name in enumerate(model_name for model_name in all_models if model_name not in MODEL_STYLES):
    styles[model_name] = {'label': model_name, 'color': plt.cm.tab10(i % 10), 'marker': DEFAULT_MARKERS[i % len(DEFAULT_MARKERS)]}

# Pyplot specs

# Times-like font (as in the IEEE papers) and font sizes
plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 22, 'axes.labelsize': 24, 'axes.labelpad': 10, 'xtick.labelsize': 21, 'ytick.labelsize': 21, 'legend.fontsize': 22
})

# One image for each future window, saved inside its folder
for future_window, window_statistics in statistics.items():
    fig, axes = make_figure(1, top_margin=0.9)
    plot_future_window(axes[0], window_statistics, styles)
    fig.suptitle(f'Prediction horizon $k = {future_window}$', fontsize=26, y=0.98)
    add_legend(fig, window_statistics.keys(), styles, y=0)
    output_path = os.path.join(results_folder, f'future_window_{future_window}', 'global_confidence_test.png')
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot to {output_path}")

# A single image with all the future windows, one row each, saved in the results folder
fig, axes = make_figure(len(statistics))
for row, (future_window, window_statistics) in zip(axes, statistics.items()):
    plot_future_window(row, window_statistics, styles)
    row[0].annotate(f'$k = {future_window}$', xy=(0, 0.5), xycoords='axes fraction', xytext=(-130, 0), textcoords='offset points', rotation=90, va='center', ha='center', fontsize=28)
# The labels of the x axes are shown only on the last row
for row in axes[:-1]:
    for ax in row:
        ax.set_xlabel('')
# The labels of the y axes of each column are aligned, whatever the width of the tick labels of each row
for column in axes.T:
    fig.align_ylabels(column)
add_legend(fig, all_models, styles, y=0)
output_path = os.path.join(results_folder, 'global_confidence_test.png')
fig.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Saved plot to {output_path}")

# A single image with the selective accuracy vs coverage plots of all the future windows side by side (sharing the y axis), zoomed on the thresholds
# from ZOOM_MIN_THRESHOLD on and without the models in ZOOM_EXCLUDED_MODELS, saved in the results folder
selected = CONFIDENCE_THRESHOLDS >= ZOOM_MIN_THRESHOLD
zoom_styles = {model_name: style for model_name, style in styles.items() if model_name not in ZOOM_EXCLUDED_MODELS}
fig, axes = plt.subplots(1, len(statistics), figsize=(ZOOM_SUBPLOT_WIDTH * len(statistics), ZOOM_SUBPLOT_HEIGHT), sharey=True, squeeze=False)
for ax, (future_window, window_statistics) in zip(axes[0], statistics.items()):
    for model_name, style in zoom_styles.items():
        if model_name not in window_statistics:
            continue
        s = window_statistics[model_name]
        # The sems are None if there is only one run
        xerr, yerr = (None, None) if s['runs'] == 1 else (s['sem_action_fractions'][selected], s['sem_accuracies'][selected])
        ax.errorbar(s['mean_action_fractions'][selected], s['mean_accuracies'][selected], xerr=xerr, yerr=yerr, capsize=4, capthick=1.5, elinewidth=1.5,
                    color=style['color'], marker=style['marker'], **LINE_STYLE)
    ax.set_title(f'$k = {future_window}$', fontsize=26)
    ax.set_xlabel('Coverage')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    style_axis(ax)
axes[0, 0].set_ylabel('Selective accuracy')
fig.tight_layout(w_pad=1.5)
add_legend(fig, zoom_styles.keys(), zoom_styles, y=0)
output_path = os.path.join(results_folder, 'global_confidence_test_zoom.png')
fig.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Saved plot to {output_path}")
