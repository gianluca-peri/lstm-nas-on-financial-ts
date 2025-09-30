import os
import urllib.request
import zipfile
import yaml
import torch
from torch import nn
import numpy as np

from lib import Dataset
from lib import models
from lib.utils import train_and_validate

os.environ['CUDA_VISIBLE_DEVICES'] = '1'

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

if config['use_gpu']:
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print('Using GPU')
    else:
        raise Exception('No GPU found. Exiting.')
else:
    device = torch.device('cpu')

data = np.loadtxt(os.path.join(config['data_folder_path'], 'Train_Dst_NoAuction_DecPre_CF_7.txt'))
train = data[:, :int(np.floor(data.shape[1] * 0.8))]
val = data[:, int(np.floor(data.shape[1] * 0.8)):]

print('Train, test, and validation datasets prepared.')
print('Train shape:', train.shape)
print('Validation shape:', val.shape)

print('Creating the datasets...')
dataset_train = Dataset(data=train, k=config['future_window_class'], T=100)
dataset_val = Dataset(data=val, k=config['future_window_class'], T=100)

print('Creating the dataloaders...')
train_loader = torch.utils.data.DataLoader(dataset=dataset_train, batch_size=config['batch_size'], shuffle=True)
val_loader = torch.utils.data.DataLoader(dataset=dataset_val, batch_size=config['batch_size'], shuffle=False)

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
    model = models.MultilayerLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes, num_layers=2, dropout=0.2)
elif config['model'] == 'multilayerspectrallstm':
    print('Using Multilayer Spectral LSTM model')
    model = models.MultilayerSpectralLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes, num_layers=2, dropout=0.2)
elif config['model'] == 'deepmultilayerspectrallstm':
    print('Using Deep Multilayer Spectral LSTM model')
    model = models.MultilayerSpectralLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes, num_layers=3, dropout=0.3)
elif config['model'] == 'lstm':
    print('Using Simple LSTM model')
    model = models.SimpleLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes)
elif config['model'] == 'heavyspectrallstm':
    print('Using Heavy Spectral LSTM model')
    model = models.HeavySpectralLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes)
elif config['model'] == 'multilayerheavyspectrallstm':
    print('Using Multilayer Heavy Spectral LSTM model')
    model = models.MultilayerHeavySpectralLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes, num_layers=2, dropout=0.2)
elif config['model'] == 'mlp':
    print('Using MLP model')
    model = models.SimpleMLPClassifier(time_series_length=100, time_series_features_length=40, hidden_dim=64)
elif config['model'] == 'mlplstm':
    print('Using MLP LSTM model')
    model = models.MLPLSTMClassifier(input_size=40, hidden_size=64, output_size=dataset_train.num_classes)
else:
    raise Exception('Unknown model selected in config.yaml. Exiting.')

number_of_model_parameters = sum(p.numel() for p in model.parameters())
percentage_of_overparametrization = (number_of_model_parameters / len(dataset_train)) * 100

print(f'Number of model parameters {number_of_model_parameters}')
print(f'Percentage of overparametrization {percentage_of_overparametrization:.2f}%')

model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])

print('Starting the training')
train_and_validate(
    model,
    config['model'],
    criterion,
    optimizer,
    config['spectral_reg_cost'],
    train_loader,
    val_loader,
    epochs=config['epochs'],
    patience=config['patience'],
    device=device,
    results_folder_path=config['training_results_folder_path']
)

