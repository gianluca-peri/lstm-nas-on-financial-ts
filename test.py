"""
This is the testing script. It loads the test dataset, the best model obtained during training (from the folder produced by the training script), and evaluates it on the test dataset. The results are printed in the console and saved in a txt file in the test results folder specified in config.yaml.
"""

import os

# Do not move this, it must be placed before importing torch
os.environ['CUDA_VISIBLE_DEVICES'] = '1' # This can be changed to select a different GPU in the machine

import shutil
import yaml
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report

from lib.datasets import Dataset

# Loading the config
with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

# Creating the test results folder, if it already exists it is deleted and created again
if os.path.exists(config['test_results_folder_path']):
    shutil.rmtree(config['test_results_folder_path'])
os.makedirs(config['test_results_folder_path'])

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

# Creating the dataset with the custom Dataset class (see lib/Dataset.py)
dataset_test = Dataset(data=data, k=config['future_window_class'], T=100)

# Printing some information about the dataset
number_of_0_classes, number_of_1_classes, number_of_2_classes = torch.bincount(dataset_test.y.long(), minlength=3).tolist()
print('Number of elements in the test dataset:', len(dataset_test))
print('Number of 0 classes in the test dataset:', number_of_0_classes)
print('Number of 1 classes in the test dataset:', number_of_1_classes)
print('Number of 2 classes in the test dataset:', number_of_2_classes)  

# Creating the dataloader
test_loader = torch.utils.data.DataLoader(dataset=dataset_test, batch_size=config['batch_size'], shuffle=False)

# Loading the model
model = torch.load(os.path.join(config['training_results_folder_path'], 'best_val_model_pytorch'), weights_only=False)

# Moving the model to the selected device
model.to(device)

# Setting the model to evaluation mode
model.eval()

# Testing the model

all_targets = []
all_predictions = []
target_names = ['class 0', 'class 1', 'class 2']

with torch.no_grad():
    for inputs, targets in tqdm(test_loader, desc="Testing"):
        # Move to GPU
        inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)

        # Forward pass
        outputs = model(inputs)

        # Get prediction
        # torch.max returns both max and argmax
        _, predictions = torch.max(outputs, 1)

        all_targets.append(targets.cpu().numpy())
        all_predictions.append(predictions.cpu().numpy())

all_targets = np.concatenate(all_targets)    
all_predictions = np.concatenate(all_predictions)  

# Printing the results with the sklearn functions

print(f'\nAccuracy score:\n{accuracy_score(all_targets, all_predictions)}')
print(f'\nClassification report:\n\n{classification_report(all_targets, all_predictions, target_names=target_names, digits=4)}')

# Write all the results in a txt file in the test folder path
with open(os.path.join(config['test_results_folder_path'], 'results.txt'), 'w') as f:
    f.write('Test results\n')
    f.write('================\n')
    f.write(f'Number of elements in the dataset: {len(dataset_test)}\n')
    f.write(f'Accuracy score: {accuracy_score(all_targets, all_predictions)}\n')
    f.write(f'Classification report:\n\n{classification_report(all_targets, all_predictions, target_names=target_names, digits=4)}\n')
