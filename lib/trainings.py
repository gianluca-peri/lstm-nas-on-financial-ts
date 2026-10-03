"""
This module contains functions for training the models.
Specifically it implements the training with gradient clipping and early stopping.
It also implements spectral regularization (eigenvalues) and eigenvector norm regularization for spectral models.
"""

import os
import shutil
import torch
import numpy as np
from datetime import datetime

# Models with spectral LSTM cells (the only ones affected by the spectral regularizations)
spectral_models = [
    'spectraldeeplob',
    'spectrallstm',
    'heavyspectrallstm',
    'multilayerspectrallstm',
    'deepmultilayerspectrallstm',
    'multilayerheavyspectrallstm'
    ]

def get_spectral_cells(model):
    """
    Returns the spectral LSTM cells of the model (one for single-layer models, one per layer for multi-layer models).
    """
    if hasattr(model.lstm, 'cell'):
        return [model.lstm.cell]
    return list(model.lstm.cells)

def apply_spectral_regularization(model, model_name, spectral_reg_cost):
    """
    Apply spectral regularization to spectral models (Lasso on eigenvalues).
    Regularizes middle eigenvalue parameters (excludes first, since always 0, and last).
    """
    if spectral_reg_cost == 0:
        return 0.0
    
    # Check if this is a spectral model
    if model_name not in spectral_models:
        return 0.0
    
    spectral_reg = 0.0
    
    # Determine which parameters to regularize based on model type
    heavy_models = ['heavyspectrallstm', 'multilayerheavyspectrallstm']
    if model_name in heavy_models:
        # Heavy models: regularize l2_diag and l3_diag (exclude l4_diag which is last)
        params_to_regularize = ['l2_diag', 'l3_diag']
    else:
        # Regular spectral models: regularize l2_diag only (exclude l3_diag which is last)
        params_to_regularize = ['l2_diag']
    
    # Handle single-layer spectral models
    if hasattr(model, 'lstm') and hasattr(model.lstm, 'cell'):
        for name, param in model.lstm.cell.named_parameters():
            if any(reg_param in name for reg_param in params_to_regularize):
                spectral_reg += torch.sum(torch.abs(param))
    
    # Handle multi-layer spectral models
    elif hasattr(model, 'lstm') and hasattr(model.lstm, 'cells'):
        for cell in model.lstm.cells:
            for name, param in cell.named_parameters():
                if any(reg_param in name for reg_param in params_to_regularize):
                    spectral_reg += torch.sum(torch.abs(param))
    
    return spectral_reg_cost * spectral_reg

def apply_eigenvector_regularization(model, model_name, eigenvector_reg_cost):
    """
    Apply eigenvector norm regularization to spectral models.
    The eigenvector of node j is column j of a varphi block (W_ij = (lambda_j - lambda_i) * varphi_ij), its
    trainable part is pushed towards unit norm with the penalty sum_j (||varphi[:, j]|| - 1)^2.
    This fixes the scale of the eigenvectors, so that the scale of the direct space weights lives in the eigenvalues.
    """
    if eigenvector_reg_cost == 0 or model_name not in spectral_models:
        return 0.0

    eigenvector_reg = 0.0
    for cell in get_spectral_cells(model):
        for name, param in cell.named_parameters():
            if name.startswith('varphi'):
                eigenvector_reg += torch.sum((torch.linalg.vector_norm(param, dim=0) - 1) ** 2)

    return eigenvector_reg_cost * eigenvector_reg

def do_one_epoch(model, model_name, criterion, optimizer, spectral_reg_cost, eigenvector_reg_cost, train_loader, device):
    model.train()
    train_loss_list = []
    for inputs, targets in train_loader:
        # Move data to GPU
        inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)

        # Zero the parameter gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(inputs)
        
        # Loss calculation
        loss = criterion(outputs, targets)

        # Spectral regularization (if applicable)
        spectral_reg_loss = apply_spectral_regularization(model, model_name, spectral_reg_cost)
        loss += spectral_reg_loss

        # Eigenvector norm regularization (if applicable)
        loss += apply_eigenvector_regularization(model, model_name, eigenvector_reg_cost)

        # Backward pass
        loss.backward()

        #Implement gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        train_loss_list.append(loss.item())

    train_loss = np.mean(train_loss_list)

    return train_loss

def get_validation_loss(model, criterion, validation_loader, device):
    model.eval()
    validation_loss_list = []
    with torch.no_grad():
        for inputs, targets in validation_loader:
            inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)      
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            validation_loss_list.append(loss.item())
    validation_loss = np.mean(validation_loss_list)
    return validation_loss


def train_and_validate(
        model, model_name, criterion, optimizer, spectral_reg_cost, eigenvector_reg_cost, train_loader, validation_loader, epochs, patience, lr_patience, lr_factor, device, results_folder_path
        ):
    train_losses = []
    validation_losses = []
    best_validation_loss = np.inf
    best_validation_epoch = 0
    last_lr_reduction_epoch = 0

    if os.path.exists(results_folder_path):
        shutil.rmtree(results_folder_path)

    os.makedirs(results_folder_path)

    for it in range(epochs):
        # Get start time
        t0 = datetime.now()

        # One epoch of training
        train_loss = do_one_epoch(model, model_name, criterion, optimizer, spectral_reg_cost, eigenvector_reg_cost, train_loader, device)

        # Validation loss calculation
        validation_loss = get_validation_loss(model, criterion, validation_loader, device)

        # Save losses
        train_losses.append(train_loss)
        validation_losses.append(validation_loss)

        # If the validation loss is the best so far, save the model
        if validation_loss < best_validation_loss:
            # A compiled model is saved as the original module (_orig_mod), so it loads as usual in the test scripts
            torch.save(getattr(model, '_orig_mod', model), os.path.join(results_folder_path, 'best_val_model_pytorch'))
            best_validation_loss = validation_loss
            best_validation_epoch = it
            print('model saved')

        # Print epoch statistics
        dt = datetime.now() - t0
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Epoch {it+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {validation_loss:.4f}, LR: {current_lr:.2e}, Duration: {dt}, Best Val Epoch: {best_validation_epoch+1}')

        # Implement early stopping
        epochs_since_improvement = it - best_validation_epoch
    
        if epochs_since_improvement >= patience:
            print(f'Early stopping triggered. No improvement for {patience} epochs, stopping at epoch {it+1}')
            break
        else:
            patience_left = patience - epochs_since_improvement
            print(f'Patience left: {patience_left}')

        # Reduce the learning rate if there has been no improvement for lr_patience epochs (counted from the last improvement or the last reduction)
        if it - max(best_validation_epoch, last_lr_reduction_epoch) >= lr_patience:
            for param_group in optimizer.param_groups:
                param_group['lr'] *= lr_factor
            last_lr_reduction_epoch = it
            print(f'No improvement for {lr_patience} epochs, learning rate reduced to {optimizer.param_groups[0]["lr"]:.2e}')

    # Save train losses and validation losses as csv
    np.savetxt(os.path.join(results_folder_path, f'train_losses.csv'), train_losses, delimiter=',')
    np.savetxt(os.path.join(results_folder_path, f'validation_losses.csv'), validation_losses, delimiter=',')