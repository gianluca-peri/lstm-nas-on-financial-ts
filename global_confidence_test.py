"""
This script performs a global test, with thresholding on prediction confidence, over all the trained models stored in the results folder (as in config.yaml).
The results folder contains one subfolder per prediction horizon (future_window_10, future_window_20, future_window_30, future_window_50, future_window_100),
each one containing one subfolder per model, each one containing one subfolder per training run (run0, run1, ...). The models of each future window folder are
tested on the labels of that horizon. For each run and each confidence threshold in CONFIDENCE_THRESHOLDS, it computes the accuracy and the action fraction
(the fraction of test samples for which the model made a prediction above the confidence threshold); for each model it then plots the mean over its runs and,
if there is more than one run, the standard deviation over the runs (shaded area in the first two plots, horizontal and vertical error bars in the accuracy vs
action fraction plot). For each future window, the results are saved as a single image with 3 plots (accuracy vs threshold, action fraction vs threshold,
accuracy vs action fraction) inside its future window folder.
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

# Loading the test data (all 3 test days, stacked in time as in the original DeepLOB setup)
data = np.hstack([
    np.loadtxt(os.path.join(config['data_folder_path'], f'Test_Dst_NoAuction_DecPre_CF_{i}.txt'))
    for i in (7, 8, 9)
])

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

# Pyplot specs

# font size
plt.rcParams.update({'font.size': 18})

# Looping over all future window folders, one image for each of them
for window_folder in window_folders:
    window_path = os.path.join(results_folder, window_folder)
    future_window = int(window_folder.split('_')[-1])

    # Creating the test dataset with the labels of this future window (see lib/datasets.py) and its dataloader
    dataset_test = Dataset(data=data, k=FUTURE_WINDOW_CLASSES[future_window], T=100)
    test_loader = torch.utils.data.DataLoader(dataset=dataset_test, batch_size=config['batch_size'], shuffle=False)

    model_folders = sorted(f for f in os.listdir(window_path) if os.path.isdir(os.path.join(window_path, f)))

    # Handling the case where the future window folder does not contain any model folders
    if len(model_folders) == 0:
        print(f"No model folders found in '{window_path}', skipping.")
        continue

    fig, (ax_acc, ax_frac, ax_tradeoff) = plt.subplots(1, 3, figsize=(17, 5))

    # Looping over all model folders in the future window folder, each one containing one subfolder per run (run0, run1, ...)
    for model_name in model_folders:
        model_folder = os.path.join(window_path, model_name)
        run_folders = sorted(f for f in os.listdir(model_folder) if os.path.isdir(os.path.join(model_folder, f)))

        # Accuracies and action fractions of each run (one value per threshold)
        run_accuracies, run_action_fractions = [], []
        for run_name in run_folders:
            model_path = os.path.join(model_folder, run_name, 'training_results', 'best_val_model_pytorch')

            if not os.path.exists(model_path):
                print(f"Model not found for {model_name}/{run_name}, skipping.")
                continue

            # Loading the model, moving it to the selected device and setting it to evaluation mode
            model = torch.load(model_path, weights_only=False)
            model.to(device)
            model.eval()

            # Collecting confidence and correctness of every test prediction (computed once, reused for all thresholds)
            confidences, correct = [], []
            with torch.no_grad():
                for inputs, targets in tqdm(test_loader, desc=f"Testing {model_name}/{run_name}"):
                    inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)
                    max_probs, predictions = torch.max(F.softmax(model(inputs), dim=1), 1)
                    confidences.append(max_probs.cpu().numpy())
                    correct.append((predictions == targets).cpu().numpy())
            confidences, correct = np.concatenate(confidences), np.concatenate(correct)

            # Computing accuracy and action fraction for each threshold (accuracy is NaN if no predictions were made)
            accuracies, action_fractions = [], []
            for threshold in CONFIDENCE_THRESHOLDS:
                mask = confidences > threshold
                accuracies.append(correct[mask].mean() if mask.any() else np.nan)
                action_fractions.append(mask.mean())
            run_accuracies.append(accuracies)
            run_action_fractions.append(action_fractions)

        if len(run_accuracies) == 0:
            print(f"No trained runs found for {model_name}, skipping.")
            continue

        # Mean and, if there is more than one run, standard deviation over the runs
        run_accuracies, run_action_fractions = np.array(run_accuracies), np.array(run_action_fractions)
        number_of_runs = len(run_accuracies)
        mean_accuracies = np.nanmean(run_accuracies, axis=0)
        mean_action_fractions = run_action_fractions.mean(axis=0)
        if number_of_runs > 1:
            std_accuracies = np.nanstd(run_accuracies, axis=0, ddof=1)
            std_action_fractions = run_action_fractions.std(axis=0, ddof=1)
        else:
            std_accuracies, std_action_fractions = None, None
        print(f"{window_folder}/{model_name}: {number_of_runs} runs, accuracy at threshold {CONFIDENCE_THRESHOLDS[0]}: {mean_accuracies[0]:.4f}" + (f" +- {std_accuracies[0]:.4f} (std)" if number_of_runs > 1 else ""))

        # Shaded areas for the plots vs threshold, horizontal and vertical error bars for accuracy vs action fraction
        color = ax_acc.plot(CONFIDENCE_THRESHOLDS, mean_accuracies, marker='o', label=model_name)[0].get_color()
        ax_frac.plot(CONFIDENCE_THRESHOLDS, mean_action_fractions, marker='o', color=color, label=model_name)
        ax_tradeoff.errorbar(mean_action_fractions, mean_accuracies, xerr=std_action_fractions, yerr=std_accuracies, marker='o', capsize=3, color=color, label=model_name)
        if number_of_runs > 1:
            ax_acc.fill_between(CONFIDENCE_THRESHOLDS, mean_accuracies - std_accuracies, mean_accuracies + std_accuracies, color=color, alpha=0.2)
            ax_frac.fill_between(CONFIDENCE_THRESHOLDS, mean_action_fractions - std_action_fractions, mean_action_fractions + std_action_fractions, color=color, alpha=0.2)

    ax_acc.set(xlabel='Confidence threshold', ylabel='Accuracy', title='Accuracy vs confidence threshold')
    ax_frac.set(xlabel='Confidence threshold', ylabel='Action fraction', title='Action fraction vs confidence threshold')
    ax_tradeoff.set(xlabel='Action fraction', ylabel='Accuracy', title='Accuracy vs action fraction')
    for ax in (ax_acc, ax_frac, ax_tradeoff):
        ax.grid(alpha=0.6)
        ax.set_box_aspect(1)
    handles, labels = ax_tradeoff.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False)
    fig.suptitle(f'Future window {future_window}')

    fig.tight_layout(w_pad=5, rect=(0, 0.08, 1, 1))
    output_path = os.path.join(window_path, 'global_confidence_test.png')
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot to {output_path}")
