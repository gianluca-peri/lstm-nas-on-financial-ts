"""
This script has nothing to do with training or testing the model: instead it performs some analysis on the training results.
Specifically, it plots the training and validation loss curves, and if the model is a spectral one, it also plots the distribution of the eigenvalues learned by the model.
"""

import os
import shutil
import yaml
import torch
from matplotlib import pyplot as plt
import numpy as np

from lib.utils import plot_loss_curves

# Defining a block of function useful for this script
#----------------------------------------------------------------------------------------------

def plot_eigenvalue_distribution(params, param_filters, title, filename, layer_prefix=""):
    """
    Plot histogram of the modulus of the eigenvalues for given parameters.

    params: iterable of (name, parameter) tuples from model.named_parameters()
    param_filters: list of strings to filter parameter names
    title: title of the plot
    filename: filename to save the plot
    layer_prefix: optional prefix for labeling layers (useful for multi-layer models)

    This function effectively plots a distribution for each parameter whose name contains
    any of the strings in param_filters.
    """
    for name, param in params:
        for filter_name in param_filters:
            if filter_name in name:
                label = f"{layer_prefix}{name}" if layer_prefix else name
                plt.hist(np.abs(param.detach().cpu().numpy()), bins=50, alpha=0.5, label=label)
    
    plt.title(title)
    plt.xlabel('|Value|')
    plt.ylabel('Frequency')
    if len(param_filters) > 1:
        plt.legend()
    plt.savefig(os.path.join(config['data_analysis_results_folder_path'], filename))
    plt.clf()

def analyze_spectral_model(model, eigenvalue_params):
    """
    Analyze spectral model eigenvalue distributions.

    This function handles single-layer spectral models.
    Specifically, it plots the global distribution of eigenvalues
    and individual distributions for each parameter specified in eigenvalue_params.
    """

    # Global eigenvalues distribution
    plot_eigenvalue_distribution(
        model.lstm.cell.named_parameters(),
        eigenvalue_params.keys(),
        'Spectral Model Eigenvalues Distribution',
        'eigenvalues_distribution.png'
    )
    
    # Individual eigenvalue distributions
    for param_name, (title, filename) in eigenvalue_params.items():
        plot_eigenvalue_distribution(
            model.lstm.cell.named_parameters(),
            [param_name],
            title,
            filename
        )

def analyze_multilayer_spectral_model(model, eigenvalue_params):
    """
    Analyze multi-layer spectral model eigenvalue distributions.
    This function handles multi-layer spectral models.
    Specifically, it plots the global distribution of eigenvalues
    and individual distributions for each parameter specified in eigenvalue_params,
    for each layer in the model.
    """
    for layer_idx, cell in enumerate(model.lstm.cells, 1):
        # Global eigenvalues distribution for this layer
        plot_eigenvalue_distribution(
            cell.named_parameters(),
            eigenvalue_params.keys(),
            f'Layer {layer_idx} Spectral Model Eigenvalues Distribution',
            f'layer_{layer_idx}_eigenvalues_distribution.png',
            f'Layer {layer_idx} '
        )
        
        # Individual eigenvalue distributions for this layer
        for param_name, (title, filename) in eigenvalue_params.items():
            plot_eigenvalue_distribution(
                cell.named_parameters(),
                [param_name],
                f'Layer {layer_idx} {title}',
                f'layer_{layer_idx}_{filename}'
            )

#----------------------------------------------------------------------------------------------

if __name__ == "__main__":

    # Select a readable font
    plt.rcParams['font.size'] = 16

    # Loading the config
    with open("config.yaml", "r") as file:
        config = yaml.safe_load(file)

    # Creating the data analysis results folder, if it already exists it is deleted and created again
    if os.path.exists(config['data_analysis_results_folder_path']):
        shutil.rmtree(config['data_analysis_results_folder_path'])
    os.makedirs(config['data_analysis_results_folder_path'])

    # Loading the training and validation losses
    train_losses_path = os.path.join(config['training_results_folder_path'], 'train_losses.csv')
    val_losses_path = os.path.join(config['training_results_folder_path'], 'validation_losses.csv')
    train_losses = np.loadtxt(train_losses_path, delimiter=',')
    val_losses = np.loadtxt(val_losses_path, delimiter=',')

    # Plotting the training and validation loss curves
    plot_loss_curves(train_losses, val_losses, config['data_analysis_results_folder_path'])

    # Define eigenvalue parameter mappings
    SPECTRAL_PARAMS = {
        'l2_diag': ('Non linear Eigenvalues Distribution', 'l2_distribution.png'),
        'l3_diag': ('Linear Eigenvalues Distribution', 'l3_distribution.png')
    }

    HEAVY_SPECTRAL_PARAMS = {
        **SPECTRAL_PARAMS,
        'l4_diag': ('Higher Order Eigenvalues Distribution', 'l4_distribution.png')
    }

    # Model-specific analysis
    model_type = config['model']

    if model_type in ['spectraldeeplob', 'spectrallstm']:
        model = torch.load(f"{config['training_results_folder_path']}/best_val_model_pytorch", weights_only=False)
        analyze_spectral_model(model, SPECTRAL_PARAMS)

    elif model_type == 'heavyspectrallstm':
        model = torch.load(f"{config['training_results_folder_path']}/best_val_model_pytorch", weights_only=False)
        analyze_spectral_model(model, HEAVY_SPECTRAL_PARAMS)

    elif model_type in ['multilayerspectrallstm', 'deepmultilayerspectrallstm']:
        model = torch.load(f"{config['training_results_folder_path']}/best_val_model_pytorch", weights_only=False)
        analyze_multilayer_spectral_model(model, SPECTRAL_PARAMS)

    elif model_type == 'multilayerheavyspectrallstm':
        model = torch.load(f"{config['training_results_folder_path']}/best_val_model_pytorch", weights_only=False)
        analyze_multilayer_spectral_model(model, HEAVY_SPECTRAL_PARAMS)
