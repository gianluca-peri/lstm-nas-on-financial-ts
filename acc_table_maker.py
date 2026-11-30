"""
Prints two tables, models (rows) x prediction horizons k (columns), at a given confidence threshold:
- selective accuracy: accuracy on the predictions whose confidence is above the threshold;
- coverage: fraction of predictions above the threshold.
Each cell is mean +- standard error over the runs, in percent.

Usage: python acc_table_maker.py -ct 80   (threshold 0.8)

It only reads the predictions saved by global_confidence_test.py, so run that first.
"""

import os
import argparse
import yaml
import numpy as np

from lib.evaluation import list_trained_runs, load_cached_run_predictions, compute_confidence_statistics

# Same thresholds (in percent) and model names as global_confidence_test.py, in table order (every model in the results folder must be listed)
CONFIDENCE_THRESHOLDS = [30, 40, 50, 60, 70, 80, 90]
MODEL_LABELS = {'mlp': 'MLP', 'lstm': 'LSTM', 'multilayerlstm': '2-layer LSTM', 'spectrallstm': 'SLSTM', 'multilayerspectrallstm': '2-layer SLSTM', 'deeplob': 'DeepLOB'}

# Reading the confidence threshold
parser = argparse.ArgumentParser(description='Prints the table of the selective accuracy of every model at every prediction horizon, at a given confidence threshold.')
parser.add_argument('-ct', type=int, required=True, help=f'confidence threshold in percent, one of {CONFIDENCE_THRESHOLDS}')
args = parser.parse_args()
if args.ct not in CONFIDENCE_THRESHOLDS:
    raise Exception(f"Confidence threshold {args.ct} not present, it must be one of {CONFIDENCE_THRESHOLDS}. Exiting.")
threshold = args.ct / 100

with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

results_folder = config['global_results_folder_path']
if not os.path.exists(results_folder):
    raise Exception(f"Results folder '{results_folder}' does not exist. Exiting.")
future_windows = sorted(int(f.split('_')[-1]) for f in os.listdir(results_folder) if f.startswith('future_window_') and os.path.isdir(os.path.join(results_folder, f)))

# Statistics at the threshold of every model of every future window: (model, future window) -> statistics
statistics = {}
for future_window in future_windows:
    window_path = os.path.join(results_folder, f'future_window_{future_window}')
    for model_name in sorted(f for f in os.listdir(window_path) if os.path.isdir(os.path.join(window_path, f))):
        run_predictions = [load_cached_run_predictions(run_path) for run_path in list_trained_runs(os.path.join(window_path, model_name))]
        if len(run_predictions) > 0:
            statistics[(model_name, future_window)] = compute_confidence_statistics(run_predictions, [threshold])

if len(statistics) == 0:
    raise Exception(f"No runs found in '{results_folder}'. Exiting.")

# Models found, in the order of MODEL_LABELS
all_models = {model_name for model_name, _ in statistics}
if not all_models <= MODEL_LABELS.keys():
    raise Exception(f"Models {sorted(all_models - MODEL_LABELS.keys())} not in MODEL_LABELS, add them. Exiting.")
models = [m for m in MODEL_LABELS if m in all_models]

# Printing the tables: one row per model, one column per future window, cells 'mean +- sem' in percent
for name, quantity in [('Selective accuracy', 'accuracies'), ('Coverage', 'coverages')]:
    rows = [['Model'] + [f'k = {future_window}' for future_window in future_windows]]
    for m in models:
        row = [MODEL_LABELS[m]]
        for future_window in future_windows:
            s = statistics.get((m, future_window))
            if s is None or np.isnan(s[f'mean_{quantity}'][0]):
                row.append('-')
            else:
                row.append(f"{100 * s[f'mean_{quantity}'][0]:.2f} +- {100 * s[f'sem_{quantity}'][0]:.2f}")
        rows.append(row)

    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    print(f"\n{name} (%) at confidence threshold {threshold}, mean +- sem over the runs")
    for row in rows:
        print('  '.join([row[0].ljust(widths[0])] + [cell.rjust(width) for cell, width in zip(row[1:], widths[1:])]))
