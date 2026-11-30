"""
Analysis of a training run (no training or testing here).
It plots the training and validation loss curves and, for the spectral models, the histograms of the learned eigenvalues.
"""

import os
import shutil
import yaml
import torch
from matplotlib import pyplot as plt
import numpy as np

from lib.evaluation import get_spectral_cells
from lib.plotting import plot_loss_curves, plot_spectral_cells_eigenvalues

# Eigenvalues of the spectral cells: parameter name -> (plot title, file name)
SPECTRAL_PARAMS = {
    'l2_diag': ('Non linear Eigenvalues Distribution', 'l2_distribution.png'),
    'l3_diag': ('Linear Eigenvalues Distribution', 'l3_distribution.png')
}

plt.rcParams['font.size'] = 16

with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)
output_folder = config['data_analysis_results_folder_path']

# Creating the output folder (deleted first if it already exists)
if os.path.exists(output_folder):
    shutil.rmtree(output_folder)
os.makedirs(output_folder)

# Loss curves
train_losses = np.loadtxt(os.path.join(config['training_results_folder_path'], 'train_losses.csv'), delimiter=',')
val_losses = np.loadtxt(os.path.join(config['training_results_folder_path'], 'validation_losses.csv'), delimiter=',')
plot_loss_curves(train_losses, val_losses, output_folder)

# Eigenvalue histograms (spectral models only)
if config['model'] in ['spectrallstm', 'multilayerspectrallstm', 'deepmultilayerspectrallstm']:
    model = torch.load(os.path.join(config['training_results_folder_path'], 'best_val_model_pytorch'), weights_only=False)
    plot_spectral_cells_eigenvalues(get_spectral_cells(model), SPECTRAL_PARAMS, output_folder)
