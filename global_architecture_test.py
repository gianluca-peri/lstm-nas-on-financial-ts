"""
Shows the architecture learned in the gates of the spectral models saved in the results folder.
It saves two images in the results folder, each a grid of histograms (rows: future windows k, columns: spectral models):
- global_architecture_test_eigenvalues.png: |l2_j|, the non linear eigenvalues of the hidden nodes j of the gates (initialized to 0);
- global_architecture_test_relevances.png: R_j, the relevance of the hidden node j, i.e. how much of the input -> output flow passes through it:
  R_j = (sum_i |W21[j, i]|) * (sum_k |W32[k, j]|). It is 0 when l2_j = 0, since W21[j, :] = -l2_j * varphi1[j, :].
Bars: mean over the runs of the number of hidden neurons per bin (log scale), error bars: standard error over the runs.
The 2-layer model has one histogram per layer. Only the saved models are read, nothing is trained or tested.
"""

import os
import yaml
import numpy as np
import matplotlib.pyplot as plt

from lib.evaluation import load_eigenvalues_and_relevances
from lib.plotting import plot_architecture_histograms

# Spectral models analysed (folder name -> name in the plots), one column each
SPECTRAL_MODELS = {'spectrallstm': 'SLSTM', 'multilayerspectrallstm': '2-layer SLSTM'}

# Okabe-Ito colorblind safe colors (the single layer one is the SLSTM color of global_confidence_test.py)
SINGLE_LAYER_COLOR = '#009E73'
LAYER_COLORS = ['#0072B2', '#E69F00', '#CC79A7']

NUMBER_OF_BINS = 50

with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

results_folder = config['global_results_folder_path']
if not os.path.exists(results_folder):
    raise Exception(f"Results folder '{results_folder}' does not exist. Exiting.")

window_folders = sorted((f for f in os.listdir(results_folder) if f.startswith('future_window_') and os.path.isdir(os.path.join(results_folder, f))), key=lambda f: int(f.split('_')[-1]))

# Reading |l2_j| and R_j of every run: (future window, model) -> quantities
quantities = {}
for window_folder in window_folders:
    future_window = int(window_folder.split('_')[-1])
    for model_name in SPECTRAL_MODELS:
        model_path = os.path.join(results_folder, window_folder, model_name)
        if not os.path.isdir(model_path):
            continue
        q = load_eigenvalues_and_relevances(model_path)
        if q is None:
            print(f"No trained runs found for {window_folder}/{model_name}, skipping.")
            continue
        quantities[(future_window, model_name)] = q
        for layer, (eigenvalues, relevances) in enumerate(zip(q['eigenvalues'], q['relevances'])):
            print(f"{window_folder}/{model_name} layer {layer + 1}: {q['runs']} runs, {eigenvalues.shape[1]} hidden neurons per run, "
                  f"median |l2| {np.median(eigenvalues):.2e}, max |l2| {eigenvalues.max():.2e}, median R {np.median(relevances):.2e}, max R {relevances.max():.2e}")

if len(quantities) == 0:
    raise Exception(f"No trained spectral models found in '{results_folder}'. Exiting.")

# Times-like font (as in global_confidence_test.py), large so the grid is readable
plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 28, 'axes.labelsize': 32, 'axes.labelpad': 10, 'xtick.labelsize': 27, 'ytick.labelsize': 27, 'legend.fontsize': 28
})

# Saving the two images
for quantity, xlabel in [('eigenvalues', 'Eigenvalue norm'), ('relevances', 'Relevance')]:
    plot_architecture_histograms(quantities=quantities, quantity=quantity, xlabel=xlabel,
                                 output_path=os.path.join(results_folder, f'global_architecture_test_{quantity}.png'),
                                 model_labels=SPECTRAL_MODELS, number_of_bins=NUMBER_OF_BINS,
                                 single_layer_color=SINGLE_LAYER_COLOR, multi_layer_colors=LAYER_COLORS)
