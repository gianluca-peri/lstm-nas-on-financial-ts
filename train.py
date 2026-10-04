"""
This is effectively the main script of the repository. It downloads the FI-2010 dataset if not already done,
creates the training and validation datasets, selects the model, and starts the training and validation procedure.
"""

import os

# Do not move this, it must be placed before importing torch
os.environ['CUDA_VISIBLE_DEVICES'] = '1' # This can be changed to select a different GPU in the machine

import urllib.request
import warnings
import zipfile
import yaml
import torch
from torch import nn
import numpy as np

from lib.datasets import Dataset
from lib import models
from lib.trainings import train_and_validate

# Loading the config
with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

# Downloading and extracting the FI-2010 dataset if not already done
# This data is taken directly from the original DeepLOB repository
if not os.path.exists(config['data_folder_path']):
    os.makedirs(config['data_folder_path'])

    print('Downloading the FI-2010 dataset...')
    urllib.request.urlretrieve(config['data_url'], config['zip_path'])

    print('Extracting the FI-2010 dataset...')
    with zipfile.ZipFile(config['zip_path'], 'r') as zip_ref:
        zip_ref.extractall(config['data_folder_path'])


# Selecting the device to run the model on
if config['use_gpu']:
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print('Using GPU')
    else:
        raise Exception('No GPU found. Exiting.')
else:
    device = torch.device('cpu')

# Loading the training data
data = np.loadtxt(os.path.join(config['data_folder_path'], 'Train_Dst_NoAuction_DecPre_CF_7.txt'))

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
dataset_train = Dataset(data=train, k=config['future_window_class'], T=100)
dataset_val = Dataset(data=val, k=config['future_window_class'], T=100)

# The custom spectral LSTMs and their LayerNorm baselines are compiled with torch.compile (their Python time loop is very slow otherwise), the other models are not
compiled_models = ['spectrallstm', 'multilayerspectrallstm', 'deepmultilayerspectrallstm', 'heavyspectrallstm', 'multilayerheavyspectrallstm', 'layernormlstm', 'multilayerlayernormlstm']
use_compile = config['model'] in compiled_models

# Creating the dataloaders
# The last smaller training batch is always dropped (compiled models need a fixed batch shape)
print('Creating the dataloaders...')
train_loader = torch.utils.data.DataLoader(dataset=dataset_train, batch_size=config['batch_size'], shuffle=True, drop_last=True)
val_loader = torch.utils.data.DataLoader(dataset=dataset_val, batch_size=config['batch_size'], shuffle=False)

# Selecting the model to use
if config['model'] == 'spectraldeeplob':
    print('Using Spectral Deeplob model')
    model = models.SpectralDeeplob(y_len = dataset_train.num_classes)
elif config['model'] == 'deeplob':
    print('Using DeepLOB model')
    model = models.Deeplob(y_len = dataset_train.num_classes)
elif config['model'] == 'spectrallstm':
    print('Using Spectral LSTM model')
    model = models.SpectralLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes)
elif config['model'] == 'multilayerlstm':
    print('Using Multilayer LSTM model')
    model = models.MultilayerLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes, num_layers=2, dropout=config['dropout'])
elif config['model'] == 'layernormlstm':
    print('Using LayerNorm LSTM model')
    model = models.LayerNormLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes)
elif config['model'] == 'multilayerlayernormlstm':
    print('Using Multilayer LayerNorm LSTM model')
    model = models.MultilayerLayerNormLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes, num_layers=2, dropout=config['dropout'])
elif config['model'] == 'multilayerspectrallstm':
    print('Using Multilayer Spectral LSTM model')
    model = models.MultilayerSpectralLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes, num_layers=2, dropout=config['dropout'])
elif config['model'] == 'deepmultilayerspectrallstm':
    print('Using Deep Multilayer Spectral LSTM model')
    model = models.MultilayerSpectralLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes, num_layers=3, dropout=config['dropout'])
elif config['model'] == 'lstm':
    print('Using Simple LSTM model')
    model = models.SimpleLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes)
elif config['model'] == 'heavyspectrallstm':
    print('Using Heavy Spectral LSTM model')
    model = models.HeavySpectralLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes)
elif config['model'] == 'multilayerheavyspectrallstm':
    print('Using Multilayer Heavy Spectral LSTM model')
    model = models.MultilayerHeavySpectralLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes, num_layers=2, dropout=config['dropout'])
elif config['model'] == 'mlp':
    print('Using MLP model')
    model = models.SimpleMLPClassifier(time_series_length=100, time_series_features_length=40, hidden_dim=64)
elif config['model'] == 'mlplstm':
    print('Using MLP LSTM model')
    model = models.MLPLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes)
else:
    raise Exception('Unknown model selected in config.yaml. Exiting.')

# Printing the number of parameters and the percentage of overparametrization
number_of_model_parameters = sum(p.numel() for p in model.parameters())
percentage_of_overparametrization = (number_of_model_parameters - len(dataset_train)) / len(dataset_train) * 100
print(f'Number of training samples {len(dataset_train)}')
print(f'Number of model parameters {number_of_model_parameters}')
print(f'Percentage of overparametrization {percentage_of_overparametrization:.2f}%')

# Moving the model to the selected device
model.to(device)

# Compiling the custom spectral LSTMs (the compiled model shares the parameters with the original one)
if use_compile:
    print('The model will be compiled with torch.compile, the compilation happens during the first batches (so the first epoch is slower)')
    # TF32 is left off on purpose (same numerics as the uncompiled models), so its warning is silenced
    warnings.filterwarnings('ignore', message='TensorFloat32')
    model = torch.compile(model, mode='reduce-overhead')

# Defining the loss function and the optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])

# Starting the training
# Note that this training function also saves the best model (in terms of validation accuracy) in the folder specified in config.yaml
print('Starting the training')
train_and_validate(
    model,
    config['model'],
    criterion,
    optimizer,
    config['spectral_reg_cost'],
    config['eigenvector_reg_cost'],
    train_loader,
    val_loader,
    epochs=config['epochs'],
    patience=config['patience'],
    lr_patience=config['lr_patience'],
    lr_factor=config['lr_factor'],
    device=device,
    results_folder_path=config['training_results_folder_path']
)

