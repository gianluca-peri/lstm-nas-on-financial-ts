import os
import shutil
import yaml
import torch
from matplotlib import pyplot as plt
import numpy as np

# Select a readable font
plt.rcParams['font.size'] = 16

with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

if os.path.exists(config['data_analysis_results_folder_path']):
    shutil.rmtree(config['data_analysis_results_folder_path'])

os.makedirs(config['data_analysis_results_folder_path'])

train_losses = np.loadtxt(f"{config['training_results_folder_path']}/train_losses.csv", delimiter=',')
val_losses = np.loadtxt(f"{config['training_results_folder_path']}/validation_losses.csv", delimiter=',')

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
plt.savefig(os.path.join(config['data_analysis_results_folder_path'], 'loss_curve.png'))
plt.clf()

if config['model'] == 'spectraldeeplob' or config['model'] == 'spectrallstm':
    model = torch.load(f"{config['training_results_folder_path']}/best_val_model_pytorch", weights_only=False)

    # Make global graph
    for name, param in model.lstm.cell.named_parameters():
        if 'l2_diag' in name or 'l3_diag' in name:
            plt.hist(param.detach().cpu().numpy(), bins=50, alpha=0.5, label=name)
    plt.title('Spectral Model Eigenvalues Distribution')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.legend()
    plt.savefig(os.path.join(config['data_analysis_results_folder_path'], 'eigenvalues_distribution.png'))
    plt.clf()

    # Make l2_diag graph
    for name, param in model.lstm.cell.named_parameters():
        if 'l2_diag' in name:
            plt.hist(param.detach().cpu().numpy(), bins=50, alpha=0.5, label=name)
    plt.title('Non linear Eigenvalues Distribution')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(config['data_analysis_results_folder_path'], 'l2_distribution.png'))
    plt.clf()

    # Make l3_diag graph
    for name, param in model.lstm.cell.named_parameters():
        if 'l3_diag' in name:
            plt.hist(param.detach().cpu().numpy(), bins=50, alpha=0.5, label=name)
    plt.title('Linear Eigenvalues Distribution')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(config['data_analysis_results_folder_path'], 'l3_distribution.png'))
    plt.clf()

elif config['model'] == 'heavyspectrallstm':
    model = torch.load(f"{config['training_results_folder_path']}/best_val_model_pytorch", weights_only=False)

    # Make global graph
    for name, param in model.lstm.cell.named_parameters():
        if 'l2_diag' in name or 'l3_diag' in name or 'l4_diag' in name:
            plt.hist(param.detach().cpu().numpy(), bins=50, alpha=0.5, label=name)
    plt.title('Spectral Model Eigenvalues Distribution')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.legend()
    plt.savefig(os.path.join(config['data_analysis_results_folder_path'], 'eigenvalues_distribution.png'))
    plt.clf()

    # Make l2_diag graph
    for name, param in model.lstm.cell.named_parameters():
        if 'l2_diag' in name:
            plt.hist(param.detach().cpu().numpy(), bins=50, alpha=0.5, label=name)
    plt.title('Non linear Eigenvalues Distribution')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(config['data_analysis_results_folder_path'], 'l2_distribution.png'))
    plt.clf()

    # Make l3_diag graph
    for name, param in model.lstm.cell.named_parameters():
        if 'l3_diag' in name:
            plt.hist(param.detach().cpu().numpy(), bins=50, alpha=0.5, label=name)
    plt.title('Linear Eigenvalues Distribution')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(config['data_analysis_results_folder_path'], 'l3_distribution.png'))
    plt.clf()

    # Make l4_diag graph
    for name, param in model.lstm.cell.named_parameters():
        if 'l4_diag' in name:
            plt.hist(param.detach().cpu().numpy(), bins=50, alpha=0.5, label=name)
    plt.title('Higher Order Eigenvalues Distribution')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(config['data_analysis_results_folder_path'], 'l4_distribution.png'))
    plt.clf()
