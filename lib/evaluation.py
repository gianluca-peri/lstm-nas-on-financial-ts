"""
Evaluation of the trained models saved in the results folder (future_window_<k>/<model>/run<i>/):
- confidence test: the test predictions of each run with their confidence (saved to disk the first time, then reloaded), and from them selective accuracy and coverage;
- architecture: eigenvalues and relevances of the hidden nodes in the gates of the spectral cells.
"""

import os
import functools
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from .datasets import Dataset

def list_trained_runs(model_path):
    """
    Takes the folder of a model, returns the paths of its runs that have a trained model (the others are skipped with a message).
    """
    run_paths = []
    for run_name in sorted(f for f in os.listdir(model_path) if os.path.isdir(os.path.join(model_path, f))):
        run_path = os.path.join(model_path, run_name)
        if os.path.exists(os.path.join(run_path, 'training_results', 'best_val_model_pytorch')):
            run_paths.append(run_path)
        else:
            print(f"Model not found for {run_path}, skipping.")
    return run_paths

# Confidence test
#----------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def load_test_data(data_folder_path):
    """
    Takes the data folder, returns the 3 test days stacked in time (as in the original DeepLOB setup).
    The files are read only at the first call, later calls reuse the data.
    """
    return np.hstack([np.loadtxt(os.path.join(data_folder_path, f'Test_Dst_NoAuction_DecPre_CF_{i}.txt')) for i in (7, 8, 9)])

def load_cached_run_predictions(run_path):
    """
    Takes the folder of a run, returns (confidences, correct) of its test predictions from the cache saved by get_run_predictions.
    """
    cache_path = os.path.join(run_path, 'global_confidence_test_results', 'predictions.npz')
    if not os.path.exists(cache_path):
        raise Exception(f"Predictions not found in '{cache_path}', run global_confidence_test.py first. Exiting.")
    cache = np.load(cache_path)
    return cache['confidences'], cache['correct']

def get_run_predictions(run_path, future_window_class, data_folder_path, batch_size, device):
    """
    Takes the folder of a run, returns (confidences, correct): the confidence (max softmax probability) and the correctness of every
    test prediction of its model. They are cached in <run>/global_confidence_test_results/predictions.npz and recomputed only if the
    model is newer than the cache.
    """
    model_path = os.path.join(run_path, 'training_results', 'best_val_model_pytorch')
    cache_path = os.path.join(run_path, 'global_confidence_test_results', 'predictions.npz')
    if os.path.exists(cache_path) and os.path.getmtime(cache_path) >= os.path.getmtime(model_path):
        return load_cached_run_predictions(run_path)

    model = torch.load(model_path, weights_only=False)
    model.to(device)
    model.eval()

    dataset_test = Dataset(data=load_test_data(data_folder_path), k=future_window_class, T=100)
    test_loader = torch.utils.data.DataLoader(dataset=dataset_test, batch_size=batch_size, shuffle=False)
    confidences, correct = [], []
    with torch.no_grad():
        for inputs, targets in tqdm(test_loader, desc=f"Testing {run_path}"):
            inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)
            max_probs, predictions = torch.max(F.softmax(model(inputs), dim=1), 1)
            confidences.append(max_probs.cpu().numpy())
            correct.append((predictions == targets).cpu().numpy())
    confidences, correct = np.concatenate(confidences), np.concatenate(correct)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez(cache_path, confidences=confidences, correct=correct)
    return confidences, correct

def compute_confidence_statistics(run_predictions, confidence_thresholds):
    """
    Takes the (confidences, correct) of each run of a model, returns, for each confidence threshold, the mean over the runs of
    selective accuracy and coverage, and their standard errors.
    """
    run_accuracies, run_coverages = [], []
    for confidences, correct in run_predictions:
        masks = [confidences > threshold for threshold in confidence_thresholds]
        # NaN accuracy if no prediction is above the threshold
        run_accuracies.append([correct[mask].mean() if mask.any() else np.nan for mask in masks])
        run_coverages.append([mask.mean() for mask in masks])

    run_accuracies, run_coverages = np.array(run_accuracies), np.array(run_coverages)
    return {'runs': len(run_accuracies),
            'mean_accuracies': np.nanmean(run_accuracies, axis=0),
            'sem_accuracies': np.nanstd(run_accuracies, axis=0, ddof=1) / np.sqrt(np.sum(~np.isnan(run_accuracies), axis=0)),
            'mean_coverages': run_coverages.mean(axis=0),
            'sem_coverages': run_coverages.std(axis=0, ddof=1) / np.sqrt(len(run_coverages))}

# Architecture of the spectral models
#----------------------------------------------------------------------------------------------

def get_spectral_cells(model):
    """
    Takes a spectral model, returns the list of its spectral cells (one per layer).
    """
    return [model.lstm.cell] if hasattr(model.lstm, 'cell') else list(model.lstm.cells)

def get_cell_eigenvalues_and_relevances(cell):
    """
    Takes a spectral cell, returns |l2_j| and R_j = (sum_i |W21[j, i]|) * (sum_k |W32[k, j]|) of its hidden nodes.
    """
    with torch.no_grad():
        W21, W32, _ = cell.compute_spectral_weights()
        relevances = W21.abs().sum(dim=1) * W32.abs().sum(dim=0)
    return cell.l2_diag.detach().abs().numpy(), relevances.numpy()

def load_eigenvalues_and_relevances(model_path):
    """
    Takes the folder of a model (with its runs), returns {'runs', 'eigenvalues', 'relevances'}, where the last two
    are lists (one per layer) of arrays of shape (runs, hidden neurons). Returns None if there are no trained runs.
    """
    run_paths = list_trained_runs(model_path)
    if len(run_paths) == 0:
        return None

    eigenvalues, relevances = None, None
    for run_path in run_paths:
        model = torch.load(os.path.join(run_path, 'training_results', 'best_val_model_pytorch'), weights_only=False, map_location='cpu')
        cells = get_spectral_cells(model)
        if eigenvalues is None:
            eigenvalues, relevances = [[] for _ in cells], [[] for _ in cells]
        for layer, cell in enumerate(cells):
            cell_eigenvalues, cell_relevances = get_cell_eigenvalues_and_relevances(cell)
            eigenvalues[layer].append(cell_eigenvalues)
            relevances[layer].append(cell_relevances)

    return {'runs': len(run_paths),
            'eigenvalues': [np.stack(values) for values in eigenvalues],
            'relevances': [np.stack(values) for values in relevances]}
