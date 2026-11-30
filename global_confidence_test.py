"""
Tests every trained model of the results folder (future_window_<k>/<model>/run<i>/) at several confidence thresholds:
a prediction counts only if its confidence (max softmax probability) is above the threshold.
For each threshold it computes the selective accuracy (accuracy on the counted predictions) and the coverage
(fraction of counted predictions), as mean +- standard error over the runs. It saves:
- <results>/global_confidence_test.png: selective accuracy vs threshold, coverage vs threshold, selective accuracy vs coverage,
  one row per future window;
- <results>/global_confidence_test_zoom.png: selective accuracy vs coverage of all the future windows side by side,
  only for thresholds >= ZOOM_MIN_THRESHOLD and without the models in ZOOM_EXCLUDED_MODELS.
The predictions of each run are cached in <run>/global_confidence_test_results/ (recomputed only if the model is newer),
so the plots can be changed without testing the models again.
"""

import os

# Must stay before importing torch: selects the GPU to use
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt

from lib.evaluation import list_trained_runs, get_run_predictions, compute_confidence_statistics
from lib.plotting import save_all_future_windows_image, save_zoom_image

CONFIDENCE_THRESHOLDS = np.round(np.arange(0.3, 0.91, 0.1), 1)

# Zoomed image settings
ZOOM_MIN_THRESHOLD = 0.6
ZOOM_EXCLUDED_MODELS = ['mlp']

# Future window (time steps) -> future_window_class of config.yaml, to select the test labels
FUTURE_WINDOW_CLASSES = {10: 0, 20: 1, 30: 2, 50: 3, 100: 4}

# Name, color and marker of each model, in legend order (Okabe-Ito colorblind safe colors, plus a marker per model).
# Every model in the results folder must be listed here.
MODEL_STYLES = {
    'mlp': {'label': 'MLP', 'color': '#56B4E9', 'marker': 'X'},
    'lstm': {'label': 'LSTM', 'color': '#E69F00', 'marker': 'o'},
    'multilayerlstm': {'label': '2-layer LSTM', 'color': '#D55E00', 'marker': 's'},
    'spectrallstm': {'label': 'SLSTM', 'color': '#009E73', 'marker': '^'},
    'multilayerspectrallstm': {'label': '2-layer SLSTM', 'color': '#0072B2', 'marker': 'D'},
    'deeplob': {'label': 'DeepLOB', 'color': '#CC79A7', 'marker': 'v'},
}

with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

# Selecting the device (used only if some run has to be tested)
if config['use_gpu']:
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print('Using GPU')
    else:
        raise Exception('No GPU found. Exiting.')
else:
    device = torch.device('cpu')
    print('Using CPU')

results_folder = config['global_results_folder_path']
if not os.path.exists(results_folder):
    raise Exception(f"Results folder '{results_folder}' does not exist. Exiting.")

window_folders = sorted((f for f in os.listdir(results_folder) if f.startswith('future_window_') and os.path.isdir(os.path.join(results_folder, f))), key=lambda f: int(f.split('_')[-1]))
if len(window_folders) == 0:
    raise Exception(f"No future window folders found in '{results_folder}'. Exiting.")

# Statistics of every model of every future window (from the caches, or testing the models)
statistics = {}
for window_folder in window_folders:
    window_path = os.path.join(results_folder, window_folder)
    future_window = int(window_folder.split('_')[-1])
    window_statistics = {}
    for model_name in sorted(f for f in os.listdir(window_path) if os.path.isdir(os.path.join(window_path, f))):
        run_paths = list_trained_runs(os.path.join(window_path, model_name))
        if len(run_paths) == 0:
            print(f"No trained runs found for {window_folder}/{model_name}, skipping.")
            continue
        run_predictions = [get_run_predictions(run_path=run_path, future_window_class=FUTURE_WINDOW_CLASSES[future_window], data_folder_path=config['data_folder_path'],
                                               batch_size=config['batch_size'], device=device) for run_path in run_paths]
        s = compute_confidence_statistics(run_predictions, CONFIDENCE_THRESHOLDS)
        window_statistics[model_name] = s
        print(f"{window_folder}/{model_name}: {s['runs']} runs, accuracy at threshold {CONFIDENCE_THRESHOLDS[0]}: {s['mean_accuracies'][0]:.4f} +- {s['sem_accuracies'][0]:.4f} (sem)")
    if len(window_statistics) == 0:
        print(f"No trained models found in '{window_path}', skipping.")
        continue
    statistics[future_window] = window_statistics

if len(statistics) == 0:
    raise Exception(f"No trained models found in '{results_folder}'. Exiting.")

# Styles of the models found, in the order of MODEL_STYLES
all_models = {model_name for window_statistics in statistics.values() for model_name in window_statistics}
if not all_models <= MODEL_STYLES.keys():
    raise Exception(f"Models {sorted(all_models - MODEL_STYLES.keys())} not in MODEL_STYLES, add them. Exiting.")
styles = {model_name: style for model_name, style in MODEL_STYLES.items() if model_name in all_models}

# Times-like font (as in the IEEE papers)
plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 22, 'axes.labelsize': 24, 'axes.labelpad': 10, 'xtick.labelsize': 21, 'ytick.labelsize': 21, 'legend.fontsize': 22
})

# One image with all the future windows
save_all_future_windows_image(statistics=statistics, styles=styles, confidence_thresholds=CONFIDENCE_THRESHOLDS,
                              output_path=os.path.join(results_folder, 'global_confidence_test.png'))

# Zoomed image
zoom_styles = {model_name: style for model_name, style in styles.items() if model_name not in ZOOM_EXCLUDED_MODELS}
save_zoom_image(statistics=statistics, styles=zoom_styles, confidence_thresholds=CONFIDENCE_THRESHOLDS, min_threshold=ZOOM_MIN_THRESHOLD,
                output_path=os.path.join(results_folder, 'global_confidence_test_zoom.png'))
