"""
This script prints a table with the selective accuracy, and one with the coverage, of every model (rows) at every prediction horizon (columns), at the confidence
threshold given, in percent, with the -ct argument (e.g. python acc_table_maker.py -ct 80 for the threshold 0.8). Each value is the mean over the runs of the model
+- the standard error of the mean, in percent. It only reads the predictions cached by global_confidence_test.py in the results folder (as in config.yaml), so that
script must be run first: an error is raised if the data is not present, or if the threshold is not one of the thresholds of global_confidence_test.py.
"""

import os
import argparse

import yaml
import numpy as np

# Confidence thresholds (in percent) and names of the models, as in global_confidence_test.py (a model folder not listed here is shown with its folder name)
CONFIDENCE_THRESHOLDS = [30, 40, 50, 60, 70, 80, 90]
MODEL_LABELS = {'mlp': 'MLP', 'lstm': 'LSTM', 'multilayerlstm': '2-layer LSTM', 'spectrallstm': 'SLSTM', 'multilayerspectrallstm': '2-layer SLSTM', 'deeplob': 'DeepLOB'}

parser = argparse.ArgumentParser(description='Prints the table of the selective accuracy of every model at every prediction horizon, at a given confidence threshold.')
parser.add_argument('-ct', type=int, required=True, help=f'confidence threshold in percent, one of {CONFIDENCE_THRESHOLDS}')
args = parser.parse_args()

if args.ct not in CONFIDENCE_THRESHOLDS:
    raise Exception(f"Confidence threshold {args.ct} not present, it must be one of {CONFIDENCE_THRESHOLDS}. Exiting.")
threshold = args.ct / 100

# Loading the config
with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

results_folder = config['global_results_folder_path']
if not os.path.exists(results_folder):
    raise Exception(f"Results folder '{results_folder}' does not exist. Exiting.")

# Future windows present in the results folder, sorted
future_windows = sorted(int(f.split('_')[-1]) for f in os.listdir(results_folder) if f.startswith('future_window_') and os.path.isdir(os.path.join(results_folder, f)))
if len(future_windows) == 0:
    raise Exception(f"No future window folders found in '{results_folder}'. Exiting.")

# Selective accuracy and coverage of every run at the threshold: (model, future window) -> one value per run
accuracies, coverages = {}, {}
for future_window in future_windows:
    window_path = os.path.join(results_folder, f'future_window_{future_window}')
    for model_name in sorted(f for f in os.listdir(window_path) if os.path.isdir(os.path.join(window_path, f))):
        model_path = os.path.join(window_path, model_name)
        for run_name in sorted(f for f in os.listdir(model_path) if os.path.isdir(os.path.join(model_path, f))):
            cache_path = os.path.join(model_path, run_name, 'global_confidence_test_results', 'predictions.npz')
            if not os.path.exists(cache_path):
                raise Exception(f"Predictions not found in '{cache_path}', run global_confidence_test.py first. Exiting.")
            cache = np.load(cache_path)
            mask = cache['confidences'] > threshold
            # The accuracy is NaN if no predictions were made
            accuracies.setdefault((model_name, future_window), []).append(cache['correct'][mask].mean() if mask.any() else np.nan)
            coverages.setdefault((model_name, future_window), []).append(mask.mean())

if len(accuracies) == 0:
    raise Exception(f"No runs found in '{results_folder}'. Exiting.")

# The models of MODEL_LABELS, in its order, then the unlisted ones
all_models = sorted({model_name for model_name, _ in accuracies})
models = [m for m in MODEL_LABELS if m in all_models] + [m for m in all_models if m not in MODEL_LABELS]

def format_cell(values):
    """
    Returns mean +- standard error of the mean (only if there is more than one value) of the given values, in percent, ignoring the NaNs.
    """
    values = np.array(values)
    values = 100 * values[~np.isnan(values)]
    if len(values) == 0:
        return '-'
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{values.mean():.2f} +- {values.std(ddof=1) / np.sqrt(len(values)):.2f}"

def print_table(title, values):
    rows = [['Model'] + [f'k = {future_window}' for future_window in future_windows]]
    rows += [[MODEL_LABELS.get(m, m)] + [format_cell(values.get((m, future_window), [])) for future_window in future_windows] for m in models]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    print(f"\n{title}")
    for row in rows:
        print('  '.join([row[0].ljust(widths[0])] + [cell.rjust(width) for cell, width in zip(row[1:], widths[1:])]))

print_table(f"Selective accuracy (%) at confidence threshold {threshold}, mean +- sem over the runs", accuracies)
print_table(f"Coverage (%) at confidence threshold {threshold}, mean +- sem over the runs", coverages)
