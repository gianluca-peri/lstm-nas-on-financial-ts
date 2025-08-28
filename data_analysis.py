import os
import shutil
import yaml
from matplotlib import pyplot as plt
import numpy as np

with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

if os.path.exists(config['data_analysis_results_folder_path']):
    shutil.rmtree(config['data_analysis_results_folder_path'])

os.makedirs(config['data_analysis_results_folder_path'])

train_losses = np.loadtxt(f"{config['training_results_folder_path']}/train_losses.csv", delimiter=',')
val_losses = np.loadtxt(f"{config['training_results_folder_path']}/validation_losses.csv", delimiter=',')

plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training and Validation Loss')
plt.savefig(os.path.join(config['data_analysis_results_folder_path'], 'loss_curve.png'))
