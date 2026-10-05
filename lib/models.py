"""
This module contains various neural network models for time series classification.
"""

import torch
from torch import nn

from .direct_space_lstms import SimpleLSTM, MLPLSTM, LayerNormLSTM, MultilayerLayerNormLSTM
from .spectral_lstms import SpectralLSTM, MultilayerSpectralLSTM, HeavySpectralLSTM, MultilayerHeavySpectralLSTM

class SimpleMLPClassifier(nn.Module):
    """
    A simple MLP classifier for time series data. It operates under the assumption of batch first.
    """
    def __init__(self, time_series_length, time_series_features_length, hidden_dim):
        super(SimpleMLPClassifier, self).__init__()
        # Per-feature normalization of the raw LOB input (prices and volumes have different scales)
        self.input_norm = nn.BatchNorm1d(time_series_features_length)
        self.flatten = nn.Flatten()
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(time_series_length * time_series_features_length, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 3)

    def forward(self, x):
        # x is 4D here: (batch, channels, height, width), the channel dimension is collapsed to get (batch, sequence_length, features)
        x = x.squeeze(1)
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

class SimpleLSTMClassifier(nn.Module):
    """
    A simple LSTM classifier for time series data.
    It uses the PyTorch nn.LSTM (one layer), the same implementation of the MultilayerLSTMClassifier.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleLSTMClassifier, self).__init__()
        # Per-feature normalization of the raw LOB input (prices and volumes have different scales)
        self.input_norm = nn.BatchNorm1d(input_size)
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Reshaping to make the data work with the LSTM architecture
        # x is 4D here: (batch, channels, height, width)
        # Collapse channel dimension
        x = x.squeeze(1)
        # x is now 3D: (batch, sequence_length, features)
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.fc(x)
        return x
    
class MLPLSTMClassifier(nn.Module):
    """
    A simple MLP LSTM classifier for time series data.
    It has a direct space non-linearity in the LSTM gates.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(MLPLSTMClassifier, self).__init__()
        # Per-feature normalization of the raw LOB input (prices and volumes have different scales)
        self.input_norm = nn.BatchNorm1d(input_size)
        self.lstm = MLPLSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Reshaping to make the data work with the LSTM architecture
        # x is 4D here: (batch, channels, height, width)
        # Collapse channel dimension
        x = x.squeeze(1)
        # x is now 3D: (batch, sequence_length, features)
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.fc(x)
        return x

class SpectralLSTMClassifier(nn.Module):
    """
    A simple spectral LSTM classifier for time series data (this implementation supports only one layer).
    It applies SPARCS (SPectral ARChitecture Search) to start as a normal LSTM and
    then, if needed, it can expand to something that has a non-linearity in the gates.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(SpectralLSTMClassifier, self).__init__()
        # Per-feature normalization of the raw LOB input (prices and volumes have different scales)
        self.input_norm = nn.BatchNorm1d(input_size)
        self.lstm = SpectralLSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Reshaping to make the data work with the LSTM architecture
        # x is 4D here: (batch, channels, height, width)
        # Collapse channel dimension
        x = x.squeeze(1)
        # x is now 3D: (batch, sequence_length, features)
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.fc(x)
        return x

class MultilayerLSTMClassifier(nn.Module):
    """
    A multi-layer LSTM classifier for time series data.
    """
    def __init__(self, input_size, hidden_size, output_size, num_layers=2):
        super(MultilayerLSTMClassifier, self).__init__()
        # Per-feature normalization of the raw LOB input (prices and volumes have different scales)
        self.input_norm = nn.BatchNorm1d(input_size)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Reshaping to make the data work with the LSTM architecture
        # x is 4D here: (batch, channels, height, width)
        # Collapse channel dimension
        x = x.squeeze(1)
        # x is now 3D: (batch, sequence_length, features)
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.fc(x)
        return x
    
class LayerNormLSTMClassifier(nn.Module):
    """
    A LSTM classifier with a LayerNorm on the gates (fair direct space baseline for the SpectralLSTMClassifier).
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(LayerNormLSTMClassifier, self).__init__()
        # Per-feature normalization of the raw LOB input (prices and volumes have different scales)
        self.input_norm = nn.BatchNorm1d(input_size)
        self.lstm = LayerNormLSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Reshaping to make the data work with the LSTM architecture
        # x is 4D here: (batch, channels, height, width)
        # Collapse channel dimension
        x = x.squeeze(1)
        # x is now 3D: (batch, sequence_length, features)
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.fc(x)
        return x

class MultilayerLayerNormLSTMClassifier(nn.Module):
    """
    A multi-layer LSTM classifier with a LayerNorm on the gates (fair direct space baseline for the MultilayerSpectralLSTMClassifier).
    """
    def __init__(self, input_size, hidden_size, output_size, num_layers=2):
        super(MultilayerLayerNormLSTMClassifier, self).__init__()
        # Per-feature normalization of the raw LOB input (prices and volumes have different scales)
        self.input_norm = nn.BatchNorm1d(input_size)
        self.lstm = MultilayerLayerNormLSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Reshaping to make the data work with the LSTM architecture
        # x is 4D here: (batch, channels, height, width)
        # Collapse channel dimension
        x = x.squeeze(1)
        # x is now 3D: (batch, sequence_length, features)
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.fc(x)
        return x
    
class MultilayerSpectralLSTMClassifier(nn.Module):
    """
    A multi-layer spectral LSTM classifier for time series data.
    It applies SPARCS (SPectral ARChitecture Search) to start as a normal LSTM and
    then, if needed, it can expand to something that has a non-linearity in the gates.
    """
    def __init__(self, input_size, hidden_size, output_size, num_layers=2):
        super(MultilayerSpectralLSTMClassifier, self).__init__()
        # Per-feature normalization of the raw LOB input (prices and volumes have different scales)
        self.input_norm = nn.BatchNorm1d(input_size)
        self.lstm = MultilayerSpectralLSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Reshaping to make the data work with the LSTM architecture
        # x is 4D here: (batch, channels, height, width)
        # Collapse channel dimension
        x = x.squeeze(1)
        # x is now 3D: (batch, sequence_length, features)
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.fc(x)
        return x
    
class HeavySpectralLSTMClassifier(nn.Module):
    """
    A heavy spectral LSTM classifier for time series data (this implementation supports only one layer).
    It has up to 4 layers in the gates.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(HeavySpectralLSTMClassifier, self).__init__()
        # Per-feature normalization of the raw LOB input (prices and volumes have different scales)
        self.input_norm = nn.BatchNorm1d(input_size)
        self.lstm = HeavySpectralLSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Reshaping to make the data work with the LSTM architecture
        # x is 4D here: (batch, channels, height, width)
        # Collapse channel dimension
        x = x.squeeze(1)
        # x is now 3D: (batch, sequence_length, features)
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.fc(x)
        return x

class MultilayerHeavySpectralLSTMClassifier(nn.Module):
    """
    A multi-layer heavy spectral LSTM classifier for time series data.
    It has up to 4 layers in the gates and the option to have multiple layers of LSTM.
    """
    def __init__(self, input_size, hidden_size, output_size, num_layers=2):
        super(MultilayerHeavySpectralLSTMClassifier, self).__init__()
        # Per-feature normalization of the raw LOB input (prices and volumes have different scales)
        self.input_norm = nn.BatchNorm1d(input_size)
        self.lstm = MultilayerHeavySpectralLSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        # Reshaping to make the data work with the LSTM architecture
        # x is 4D here: (batch, channels, height, width)
        # Collapse channel dimension
        x = x.squeeze(1)
        # x is now 3D: (batch, sequence_length, features)
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.fc(x)
        return x

class Deeplob(nn.Module):
    """
    The standard DeepLOB model as described in the DeepLOB paper.
    """
    def __init__(self, y_len):
        super().__init__()
        self.y_len = y_len
        
        # convolution blocks
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(1,2), stride=(1,2)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(1,2), stride=(1,2)),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.Tanh(),
            nn.BatchNorm2d(32),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(1,10)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
        )
        
        # inception moduels
        self.inp1 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(1,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(3,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
        )
        self.inp2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(1,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(5,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
        )
        self.inp3 = nn.Sequential(
            nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(1,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
        )
        
        # lstm layers
        self.lstm = nn.LSTM(input_size=192, hidden_size=64, batch_first=True)
        self.fc1 = nn.Linear(64, self.y_len)

    def forward(self, x):
    
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        
        x_inp1 = self.inp1(x)
        x_inp2 = self.inp2(x)
        x_inp3 = self.inp3(x)  
        
        x = torch.cat((x_inp1, x_inp2, x_inp3), dim=1)
        
        x = x.permute(0, 2, 1, 3)
        x = torch.reshape(x, (-1, x.shape[1], x.shape[2]))
        
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.fc1(x)
        
        return x

class SpectralDeeplob(nn.Module):
    """
    A DeepLOB variant that uses Spectral LSTM (up to one extra non-linear layer in the gates)
    instead of a simple LSTM.
    """
    def __init__(self, y_len):
        super().__init__()
        self.y_len = y_len
        
        # convolution blocks
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(1,2), stride=(1,2)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(1,2), stride=(1,2)),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.Tanh(),
            nn.BatchNorm2d(32),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(1,10)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
        )
        
        # inception moduels
        self.inp1 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(1,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(3,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
        )
        self.inp2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(1,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(5,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
        )
        self.inp3 = nn.Sequential(
            nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(1,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
        )
        
        # lstm layers
        self.lstm = SpectralLSTM(input_size=192, hidden_size=64, batch_first=True)
        self.fc1 = nn.Linear(64, self.y_len)

    def forward(self, x):

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        
        x_inp1 = self.inp1(x)
        x_inp2 = self.inp2(x)
        x_inp3 = self.inp3(x)  
        
        x = torch.cat((x_inp1, x_inp2, x_inp3), dim=1)
        
        x = x.permute(0, 2, 1, 3)
        x = torch.reshape(x, (-1, x.shape[1], x.shape[2]))
        
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.fc1(x)
        
        return x
