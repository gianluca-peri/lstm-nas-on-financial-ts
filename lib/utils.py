"""
This module contains utility functions.
"""

import os
from matplotlib import pyplot as plt

def plot_loss_curves(train_losses, val_losses, data_analysis_results_folder_path):
    """Plot training and validation loss curves."""

    # Select a readable font
    plt.rcParams['font.size'] = 16

    # Remove all the 0 elements since they correspond to early stopping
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