import os
import urllib.request
import zipfile
import yaml
import torch
from torch import nn
import numpy as np


from helpers import Dataset
from helpers import models
from helpers.utils import train_and_validate

# Loading the config
with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

if not os.path.exists(config['data_folder_path']):
    os.makedirs(config['data_folder_path'])

    print('Downloading the FI-2010 dataset...')
    urllib.request.urlretrieve(config['data_url'], config['zip_path'])

    print('Extracting the FI-2010 dataset...')
    with zipfile.ZipFile(config['zip_path'], 'r') as zip_ref:
        zip_ref.extractall(config['data_folder_path'])

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print('Using device:', device)

data = np.loadtxt(os.path.join(config['data_folder_path'], 'Train_Dst_NoAuction_DecPre_CF_7.txt'))
train = data[:, :int(np.floor(data.shape[1] * 0.8))]
val = data[:, int(np.floor(data.shape[1] * 0.8)):]
test = np.loadtxt(os.path.join(config['data_folder_path'], 'Test_Dst_NoAuction_DecPre_CF_7.txt'))

print('Train, test, and validation datasets prepared.')
print('Train shape:', train.shape)
print('Validation shape:', val.shape)
print('Test shape:', test.shape)

print('Creating the datasets...')
dataset_train = Dataset(data=train, k=config['future_window_class'], T=100)
dataset_val = Dataset(data=val, k=config['future_window_class'], T=100)
dataset_test = Dataset(data=test, k=config['future_window_class'], T=100)

print('Creating the dataloaders...')
train_loader = torch.utils.data.DataLoader(dataset=dataset_train, batch_size=config['batch_size'], shuffle=True)
val_loader = torch.utils.data.DataLoader(dataset=dataset_val, batch_size=config['batch_size'], shuffle=False)
test_loader = torch.utils.data.DataLoader(dataset=dataset_test, batch_size=config['batch_size'], shuffle=False)

model = models.deeplob(y_len = dataset_train.num_classes, device=device)
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])

print('Starting the training')
train_losses, val_losses = train_and_validate(
    model,
    criterion,
    optimizer,
    train_loader,
    val_loader,
    epochs=config['epochs'],
    device=device,
    results_folder_path=config['training_results_folder_path']
)

