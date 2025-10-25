"""
This is effectively the main script of the repository. It downloads the FI-2010 dataset if not already done,
creates the training and validation datasets, selects the model, and starts the training and validation procedure.
"""

import os
from time import time

# Do not move this, it must be placed before importing torch
os.environ['CUDA_VISIBLE_DEVICES'] = '1' # This can be changed to select a different GPU in the machine

import torch
from torch import nn
import numpy as np
from datetime import datetime

from lib.datasets import Dataset
from lib import models
from sklearn.metrics import accuracy_score, classification_report
from matplotlib import pyplot as plt
from torch.optim.lr_scheduler import StepLR

# Downloading and extracting the FI-2010 dataset if not already done
# This data is taken directly from the original DeepLOB repository
if not os.path.exists('data'):
    raise Exception(f"Data folder 'data' does not exist. Exiting.")

# Selecting the device to run the model on
if torch.cuda.is_available():
    device = torch.device('cuda')
    print('Using GPU')
else:
    raise Exception('No GPU found. Exiting.')

# Loading the training data
data = np.loadtxt(os.path.join('data', 'Train_Dst_NoAuction_DecPre_CF_7.txt'))
test_data = np.loadtxt(os.path.join('data', 'Test_Dst_NoAuction_DecPre_CF_7.txt'))

# Splitting the data into train and validation sets
train = data[:, :int(np.floor(data.shape[1] * 0.8))]
val = data[:, int(np.floor(data.shape[1] * 0.8)):]

print('Train, test, and validation datasets prepared.')
print('Train shape:', train.shape)
print('Validation shape:', val.shape)

# Creating the datasets with the custom Dataset class (see lib/Dataset.py)
# k is the number of points in the future used to create the classes
# T is the length of the time series used as input to the model (100 in the original DeepLOB paper)
print('Creating the datasets...')
dataset_train = Dataset(data=train, k=4, T=100)
dataset_val = Dataset(data=val, k=4, T=100)
dataset_test = Dataset(data=test_data, k=4, T=100)

# Creating the dataloaders
print('Creating the dataloaders...')
train_loader = torch.utils.data.DataLoader(dataset=dataset_train, batch_size=128, shuffle=True)
val_loader = torch.utils.data.DataLoader(dataset=dataset_val, batch_size=128, shuffle=False)
test_loader = torch.utils.data.DataLoader(dataset=dataset_test, batch_size=128, shuffle=False)

# Selecting the model to use
print('Using Multilayer Spectral LSTM model')
model = models.MultilayerSpectralLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes, num_layers=2, dropout=0.0)

# Printing the number of parameters and the percentage of overparametrization
number_of_model_parameters = sum(p.numel() for p in model.parameters())
percentage_of_overparametrization = (number_of_model_parameters - len(dataset_train)) / len(dataset_train) * 100
print(f'Number of training samples {len(dataset_train)}')
print(f'Number of model parameters {number_of_model_parameters}')
print(f'Percentage of overparametrization {percentage_of_overparametrization:.2f}%')

# Moving the model to the selected device
model.to(device)

epochs = 200
reg_strength = 0.0001
learning_rate = 0.0001

# Defining the loss function and the optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=reg_strength)
scheduler = StepLR(optimizer, step_size=50, gamma=0.1)

# Starting the training
# Note that this training function also saves the best model (in terms of validation accuracy) in the folder specified in config.yaml
print('Starting the training')

model.train()

train_losses = []
validation_losses = []

for epoch in range(epochs):
    start_time = datetime.now()
    print(f'Epoch {epoch+1}/{epochs}')

    train_loss = 0.0
    validation_loss = 0.0

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)      
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        train_loss += loss.item()

        # Gradient clipping seems necessary!
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

    scheduler.step()

    train_loss /= len(train_loader)
    train_losses.append(train_loss)
    print(f'Training Loss: {train_loss:.4f}')

    model.eval()
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)      
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            validation_loss += loss.item()
        
        validation_loss /= len(val_loader)
        validation_losses.append(validation_loss)
        print(f'Validation Loss: {validation_loss:.4f}')

    dt = datetime.now() - start_time
    print(f'Epoch {epoch+1} completed in {dt}')

# Test the final model on the test set
print('Testing the final model on the test set...')
model.eval()
all_targets = []
all_predictions = []
for inputs, targets in test_loader:
    inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)      
    outputs = model(inputs)
    _, predictions = torch.max(outputs, 1)

    all_targets.append(targets.cpu().numpy())
    all_predictions.append(predictions.cpu().numpy())

all_targets = np.concatenate(all_targets)    
all_predictions = np.concatenate(all_predictions)
print(f'\nFinal Test Accuracy score:\n{accuracy_score(all_targets, all_predictions)}')
print(f'\nFinal Test Classification report:\n\n{classification_report(all_targets, all_predictions, digits=4)}')

# Saving the model
save_folder_path = 'double_descent_results'

if not os.path.exists(save_folder_path):
    os.makedirs(save_folder_path)

# Save the trained model
model_save_path = os.path.join(save_folder_path, 'final_model_pytorch')
torch.save(model, model_save_path)
print(f'Model saved at {model_save_path}')

# Save the Final Test Results
results_save_path = os.path.join(save_folder_path, 'final_test_results.txt')
with open(results_save_path, 'w') as f:
    f.write('Final Test results\n')
    f.write('================\n')
    f.write(f'Number of elements in the test dataset: {len(dataset_test)}\n')
    f.write(f'Final Test Accuracy score: {accuracy_score(all_targets, all_predictions)}\n')
    f.write(f'Final Test Classification report:\n\n{classification_report(all_targets, all_predictions, digits=4)}\n')

# Save a plot of the training and validation losses
plt.figure()
plt.plot(range(1, epochs+1), train_losses, label='Training Loss')
plt.plot(range(1, epochs+1), validation_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Losses')
plt.legend()
plt.grid()
loss_plot_save_path = os.path.join(save_folder_path, 'loss_plot.png')
plt.savefig(loss_plot_save_path)
print(f'Loss plot saved at {loss_plot_save_path}')


