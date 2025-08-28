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
    """Characterizes a dataset for PyTorch"""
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

# A function to encapsulate the training loop
def train_and_validate(model, criterion, optimizer, train_loader, validation_loader, epochs, patience, spectral, device, results_folder_path):
    
    train_losses = np.zeros(epochs)
    validation_losses = np.zeros(epochs)
    best_validation_loss = np.inf
    best_validation_epoch = 0

    if os.path.exists(results_folder_path):
        shutil.rmtree(results_folder_path)

    os.makedirs(results_folder_path)

    for it in range(epochs):

        model.train()
        t0 = datetime.now()
        train_loss_list = []
        for inputs, targets in train_loader:
            # move data to GPU
            inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)
            # print("inputs.shape:", inputs.shape)
            # zero the parameter gradients
            optimizer.zero_grad()
            # Forward pass
            # print("about to get model output")
            outputs = model(inputs)
            # print("done getting model output")
            # print("outputs.shape:", outputs.shape, "targets.shape:", targets.shape)
            loss = criterion(outputs, targets)
            
            # Add spectral (L1) regularization term if the model is spectral
            if spectral:
                spectral_reg = 0
                for name, param in model.lstm.cell.named_parameters():
                    if 'l1_diag' in name or 'l2_diag' in name:
                        spectral_reg += torch.abs(param).sum()
                loss += 0.00001 * spectral_reg

            # Backward and optimize
            # print("about to optimize")
            loss.backward()
            optimizer.step()
            train_loss_list.append(loss.item())
        # Get train loss and test loss
        train_loss = np.mean(train_loss_list)

        model.eval()
        validation_loss_list = []
        for inputs, targets in validation_loader:
            inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)      
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            validation_loss_list.append(loss.item())
        validation_loss = np.mean(validation_loss_list)

        # Save losses
        train_losses[it] = train_loss
        validation_losses[it] = validation_loss

        if validation_loss < best_validation_loss:
            torch.save(model, os.path.join(results_folder_path, 'best_val_model_pytorch'))
            best_validation_loss = validation_loss
            best_validation_epoch = it
            print('model saved')

        # Implement early stopping
        epochs_since_improvement = it - best_validation_epoch
    
        if epochs_since_improvement > patience:
            print(f'Early stopping triggered. No improvement for {patience} epochs, stopping at epoch {it+1}')
            break
        else:
            patience_left = patience - epochs_since_improvement
            print(f'Patience left: {patience_left}')

        dt = datetime.now() - t0
        print(f'Epoch {it+1}/{epochs}, Train Loss: {train_loss:.4f}, \
          Validation Loss: {validation_loss:.4f}, Duration: {dt}, Best Val Epoch: {best_validation_epoch+1}')

    # Save train losses and validation losses as csv
    np.savetxt(os.path.join(results_folder_path, f'train_losses.csv'), train_losses, delimiter=',')
    np.savetxt(os.path.join(results_folder_path, f'validation_losses.csv'), validation_losses, delimiter=',')