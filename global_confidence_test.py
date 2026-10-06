"""
This script performs a global test, with thresholding on prediction confidence, over all the trained models stored in the results folder (as in config.yaml).
The results folder contains one subfolder per prediction horizon (future_window_10, future_window_20, future_window_30, future_window_50, future_window_100),
each one containing one subfolder per model, each one containing one subfolder per training run (run0, run1, ...). The models of each future window folder are
tested on the labels of that horizon. For each run and each confidence threshold in CONFIDENCE_THRESHOLDS, it computes the accuracy and the action fraction
(the fraction of test samples for which the model made a prediction above the confidence threshold); for each model it then plots the mean over its runs and,
if there is more than one run, the standard error of the mean over the runs (shaded area in the first two plots, horizontal and vertical error bars in the
accuracy vs action fraction plot). For each future window, the results are saved as a single image with 3 plots (accuracy vs threshold, action fraction vs
threshold, accuracy vs action fraction) inside its future window folder, and a single image with all the future windows (one row each) is saved in the results folder.
The confidence and correctness of every test prediction of each run are computed only once and cached in the global_confidence_test_results folder of the run
(they are computed again only if the model of the run is newer than its cache), so the plots can be changed without testing the models again.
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

from lib.datasets import Dataset

# Setting the confidence thresholds for the global test
CONFIDENCE_THRESHOLDS = np.round(np.arange(0.3, 0.91, 0.1), 1)

# Future window (in time steps) of each future window folder -> future_window_class (as in config.yaml) used to select its labels
FUTURE_WINDOW_CLASSES = {10: 0, 20: 1, 30: 2, 50: 3, 100: 4}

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

def plot_future_window(axes, window_statistics, colors):
    """
    Plots the statistics of all the models of a future window on a row of 3 axes (accuracy vs threshold, action fraction vs threshold, accuracy vs action fraction):
    mean over the runs with the standard error of the mean as shaded area (first two plots) or horizontal and vertical error bars (third plot).
    """
    ax_acc, ax_frac, ax_tradeoff = axes
    for model_name, s in window_statistics.items():
        color = colors[model_name]
        ax_acc.plot(CONFIDENCE_THRESHOLDS, s['mean_accuracies'], marker='o', color=color, label=model_name)
        ax_frac.plot(CONFIDENCE_THRESHOLDS, s['mean_action_fractions'], marker='o', color=color, label=model_name)
        ax_tradeoff.errorbar(s['mean_action_fractions'], s['mean_accuracies'], xerr=s['sem_action_fractions'], yerr=s['sem_accuracies'], marker='o', capsize=3, color=color, label=model_name)
        if s['runs'] > 1:
            ax_acc.fill_between(CONFIDENCE_THRESHOLDS, s['mean_accuracies'] - s['sem_accuracies'], s['mean_accuracies'] + s['sem_accuracies'], color=color, alpha=0.2)
            ax_frac.fill_between(CONFIDENCE_THRESHOLDS, s['mean_action_fractions'] - s['sem_action_fractions'], s['mean_action_fractions'] + s['sem_action_fractions'], color=color, alpha=0.2)

    ax_acc.set(xlabel='Confidence threshold', ylabel='Accuracy', title='Accuracy vs confidence threshold')
    ax_frac.set(xlabel='Confidence threshold', ylabel='Action fraction', title='Action fraction vs confidence threshold')
    ax_tradeoff.set(xlabel='Action fraction', ylabel='Accuracy', title='Accuracy vs action fraction')
    for ax in axes:
        ax.grid(alpha=0.6)
        ax.set_box_aspect(1)

def add_legend(fig, model_names, colors):
    """
    Adds a single legend with the given models at the bottom of the figure.
    """
    handles = [Line2D([], [], marker='o', color=colors[model_name], label=model_name) for model_name in model_names]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False)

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

# Every model has the same color in all the plots
all_models = sorted({model_name for window_statistics in statistics.values() for model_name in window_statistics})
colors = {model_name: plt.cm.tab10(i % 10) for i, model_name in enumerate(all_models)}

# Pyplot specs

# font size
plt.rcParams.update({'font.size': 18})

# One image for each future window, saved inside its folder
for future_window, window_statistics in statistics.items():
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    plot_future_window(axes, window_statistics, colors)
    add_legend(fig, window_statistics.keys(), colors)
    fig.suptitle(f'Future window {future_window}')
    fig.tight_layout(w_pad=5, rect=(0, 0.08, 1, 1))
    output_path = os.path.join(results_folder, f'future_window_{future_window}', 'global_confidence_test.png')
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot to {output_path}")

# A single image with all the future windows, one row each, saved in the results folder
fig, axes = plt.subplots(len(statistics), 3, figsize=(20, 5 * len(statistics)), squeeze=False)
for row, (future_window, window_statistics) in zip(axes, statistics.items()):
    plot_future_window(row, window_statistics, colors)
    row[0].annotate(f'Future window {future_window}', xy=(-0.45, 0.5), xycoords='axes fraction', rotation=90, va='center', ha='center', fontsize=22)
# The titles of the columns are shown only on the first row
for row in axes[1:]:
    for ax in row:
        ax.set_title('')
add_legend(fig, all_models, colors)
fig.tight_layout(w_pad=5, h_pad=2, rect=(0.03, 0.8 / (5 * len(statistics)), 1, 1))
output_path = os.path.join(results_folder, 'global_confidence_test.png')
fig.savefig(output_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"Saved plot to {output_path}")
