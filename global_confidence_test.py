"""
This script performs a global test, with thresholding on prediction confidence, over multiple trained models stored in a specified results folder (as in config.yaml). For each model, it calculates and prints the accuracy and action fraction (the fraction of test samples for which the model made a prediction above the confidence threshold). The confidence threshold can be adjusted in the CONFIDENCE_THRESHOLD variable.
"""

import os

# Do not move this, it must be placed before importing torch
os.environ['CUDA_VISIBLE_DEVICES'] = '1' # This can be changed to select a different GPU in the machine

import yaml
import torch
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
from sklearn.metrics import accuracy_score

from lib.datasets import Dataset

# Setting the confidence threshold for the global test
CONFIDENCE_THRESHOLD = 0.9

# Loading the config
with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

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
# WARNING: the prediction horizon is taken from config.yaml and used for ALL models in the results folder,
# so every model there must have been trained with this same future_window_class, otherwise it is
# silently evaluated on the wrong labels
dataset_test = Dataset(data=data, k=config['future_window_class'], T=100)

# Creating the dataloader
test_loader = torch.utils.data.DataLoader(dataset=dataset_test, batch_size=config['batch_size'], shuffle=False)

# Setting the results folder according to config.yaml
results_folder = config['global_results_folder_path']

# Handling the case where the results folder does not exist
if not os.path.exists(results_folder):
    raise Exception(f"Results folder '{results_folder}' does not exist. Exiting.")

results = []
model_folders = [f for f in os.listdir(results_folder) if os.path.isdir(os.path.join(results_folder, f))]

# Handling the case where the results folder does not contain any model folders
if len(model_folders) == 0:
    raise Exception(f"No model folders found in '{results_folder}'. Exiting.")

# Looping over all model folders in the results folder
for model_name in model_folders:
    print(f"Testing model: {model_name}")
    model_path = os.path.join(results_folder, model_name, 'training_results', 'best_val_model_pytorch')
    
    if not os.path.exists(model_path):
        print(f"Model not found for {model_name}, skipping.")
        continue
    
    # Loading the model
    model = torch.load(model_path, weights_only=False)

    # Moving the model to the selected device
    model.to(device)

    # Setting the model to evaluation mode
    model.eval()

    all_targets = []
    confident_predictions = []
    confident_targets = []
    
    num_predictions = 0

    with torch.no_grad():
        for inputs, targets in tqdm(test_loader, desc=f"Testing {model_name}"):
            inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)

            outputs = model(inputs)
            probabilities = F.softmax(outputs, dim=1)

            max_probs, predictions = torch.max(probabilities, 1)

            # Selecting only predictions with confidence above the threshold
            confident_mask = max_probs > CONFIDENCE_THRESHOLD
            if confident_mask.sum() > 0:
                confident_predictions.append(predictions[confident_mask].cpu().numpy())
                confident_targets.append(targets[confident_mask].cpu().numpy())

            # Updating the number of predictions made
            num_predictions += confident_mask.sum().item()

    # Setting the accuracy at zero if no predictions were made
    # Else, calculating the accuracy normally on the confident predictions
    if len(confident_predictions) > 0:
        # Note: the concatenation is really necessary: we are working with batches
        confident_predictions = np.concatenate(confident_predictions)
        confident_targets = np.concatenate(confident_targets)
        accuracy = accuracy_score(confident_targets, confident_predictions)
    else:
        accuracy = 0

    # Calculating the action fraction
    action_fraction = num_predictions / len(dataset_test)
    
    results.append({
        'model': model_name,
        'accuracy': accuracy,
        'action_fraction': action_fraction
    })

print("\n--- Global Confidence Test Results ---")
print(f"Confidence Threshold: {CONFIDENCE_THRESHOLD}\n")
print("{:<30} | {:<15} | {:<20}".format("Model", "Accuracy", "Action Fraction"))
print("-" * 65)
for result in results:
    print("{:<30} | {:<15.4f} | {:<20.4f}".format(result['model'], result['accuracy'], result['action_fraction']))
