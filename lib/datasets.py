"""
This module contains dataset handling and building functions. This is made to work with the FI-2010 dataset.
In particular note that the data is assumed to be already preprocessed, so normalized, and the labels are already
calculated and placed in the last 5 columns of the data (the labels are obtained with the process described in the
DeepLOB paper).
"""

import os
import shutil
import torch
import numpy as np
from datetime import datetime
from torch.utils.data import Dataset
from torch.nn import functional as F

def prepare_x(data):
    '''
    This function is used to cut the first 40 entries (the features).
    '''
    df1 = data[:40, :].T
    return np.array(df1)

def get_label_data(data):
    '''
    This function is used to get the last 5 entries (the labels at different furure horizons).
    Specifically:
    The first one has future horizon k = 10 (10 time steps)
    The second one has k = 20
    The third one has k = 30
    The fouth one has k = 50
    The last one has k = 100
    '''
    lob = data[-5:, :].T
    return lob

def data_classification(X, Y, T):
    """
    This function creates the input-output pairs for the model.
    X is the input data of shape (N, D) where N is the number of time points and D is the number of features (40 in this case).
    Y is the label data of shape (N, 5) where N is the number of time points and 5 is the number of future horizons.
    T is the length of the input sequence (100 in this case).
    The function returns:
    dataX: a 3D tensor of shape (N-T+1, T, D) where each slice dataX[i] is a sequence of length T.
    dataY: a 1D tensor of shape (N-T+1,) where each element dataY[i] is the label corresponding to the end of the sequence dataX[i].
    """
    N, D = X.shape
    df = np.array(X)
    dY = np.array(Y)

    # This will remove the first T - 1 elements
    # This is needed because there isn't enough history to form a complete input sequence
    dataY = dY[T - 1:N]

    # This creates a 3D tensor with:
    # N-T+1 number of samples (sliding window)
    # T window length in time
    # D number of features per time point
    dataX = np.zeros((N - T + 1, T, D))
    for i in range(T, N + 1):
        dataX[i - T] = df[i - T:i, :]

    return dataX, dataY

def torch_data(x, y):
    '''
    Coverts data and labels in the standard torch format.
    '''
    x = torch.from_numpy(x)
    x = torch.unsqueeze(x, 1)
    y = torch.from_numpy(y)
    y = F.one_hot(y, num_classes=3)
    return x, y

class Dataset(Dataset):
    """This creates the classification dataset for FI-2010."""
    def __init__(self, data, k, T):
        self.k = k # ATTENTION: this chooses from 1 to 5, it is NOT the time step dim (so k=1 is k=20 in reality)
        self.T = T # the length of the input sequence
        self.num_classes = 3
            
        x = prepare_x(data) # shape: (N, 40)
        y = get_label_data(data) # shape: (N, 5)
        x, y = data_classification(x, y, self.T) # This will produce the input-output pairs for the model
        y = y[:,self.k] - 1 # This will select the chosen future time dimension for the labels

        self.length = len(x)

        x = torch.from_numpy(x)
        self.x = torch.unsqueeze(x, 1)
        self.y = torch.from_numpy(y)

    def __len__(self):
        """Denotes the total number of samples"""
        return self.length

    def __getitem__(self, index):
        """Generates samples of data"""
        return self.x[index], self.y[index]