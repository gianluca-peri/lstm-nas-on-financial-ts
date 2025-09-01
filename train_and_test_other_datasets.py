import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import numpy as np
import time
import os
import copy

# Import custom models
from lib.models import SimpleLSTMClassifier, SpectralLSTMClassifier

# Try to import sktime for dataset loading
try:
    from sktime.datasets import load_UCR_UEA_dataset
except ImportError:
    print("sktime not found. Please install it using: pip install sktime")
    exit()

# --- Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 500
BATCH_SIZE = 64
LEARNING_RATE = 0.0001
PATIENCE = 10
GRAD_CLIP_MAX_NORM = 1.0
RESULTS_FILE = "results_multiple_datasets.txt"

# --- Datasets and Models to Test ---
DATASETS = ["PenDigits", "FaceDetection", "PhonemeSpectra"]
MODELS = {"simple_lstm": SimpleLSTMClassifier, "spectral_lstm": SpectralLSTMClassifier}

def load_and_prepare_data(dataset_name):
    """Loads a UCR dataset and prepares it for PyTorch."""
    print(f"\n--- Loading and preparing dataset: {dataset_name} ---")
    X, y = load_UCR_UEA_dataset(name=dataset_name, return_X_y=True)

    # sktime loads UCR data into a pandas DataFrame where each cell is a pd.Series.
    # We need to convert this into a 3D numpy array of shape (n_samples, seq_len, n_features)
    # For the specified datasets which are univariate, n_features will be 1.
    X = np.stack(X.iloc[:,0].to_list(), axis=0)
    
    # Ensure data is in the format (n_samples, seq_len, n_features)
    if X.ndim == 2:
        X = np.expand_dims(X, axis=2)
        
    # Ensure the numpy array is of a float type before converting to tensor
    X = X.astype(np.float32)

    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    num_classes = len(label_encoder.classes_)
    input_size = X.shape[2]
    
    print(f"Dataset shape: {X.shape}")
    print(f"Number of classes: {num_classes}")

    # Split into train+val and test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Split train+val into train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val # 0.25 * 0.8 = 0.2
    )

    # --- Data Standardization ---
    # Reshape data for the scaler (expects 2D array)
    train_samples, train_seq_len, train_features = X_train.shape
    val_samples, _, _ = X_val.shape
    test_samples, _, _ = X_test.shape
    
    X_train_reshaped = X_train.reshape(-1, train_features)
    X_val_reshaped = X_val.reshape(-1, train_features)
    X_test_reshaped = X_test.reshape(-1, train_features)

    # Fit scaler ONLY on training data to prevent data leakage
    scaler = StandardScaler()
    scaler.fit(X_train_reshaped)

    # Apply the scaler to all datasets
    X_train_scaled = scaler.transform(X_train_reshaped)
    X_val_scaled = scaler.transform(X_val_reshaped)
    X_test_scaled = scaler.transform(X_test_reshaped)

    # Reshape back to 3D for the LSTM
    X_train = X_train_scaled.reshape(train_samples, train_seq_len, train_features)
    X_val = X_val_scaled.reshape(val_samples, train_seq_len, train_features)
    X_test = X_test_scaled.reshape(test_samples, train_seq_len, train_features)
    # --- End Standardization ---

    # Convert to PyTorch Tensors
    X_train_tensor = torch.FloatTensor(X_train).to(DEVICE)
    y_train_tensor = torch.LongTensor(y_train).to(DEVICE)
    X_val_tensor = torch.FloatTensor(X_val).to(DEVICE)
    y_val_tensor = torch.LongTensor(y_val).to(DEVICE)
    X_test_tensor = torch.FloatTensor(X_test).to(DEVICE)
    y_test_tensor = torch.LongTensor(y_test).to(DEVICE)

    # Create DataLoaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    return train_loader, val_loader, test_loader, input_size, num_classes

def train_model(model, train_loader, val_loader, model_name, dataset_name):
    """Trains the model and returns the state dict of the best model."""
    print(f"\n--- Training {model_name} on {dataset_name} ---")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_epoch = 0
    best_model_state_dict = None

    for epoch in range(EPOCHS):
        start_time = time.time()
        model.train()
        train_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient Clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_MAX_NORM)
            
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)

        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        
        epoch_time = time.time() - start_time

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Time: {epoch_time:.2f}s | "
            f"Best Epoch: {best_epoch} | "
            f"Patience left: {PATIENCE - epochs_no_improve}"
        )

        # Early stopping and saving best model state in memory
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state_dict = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            best_epoch = epoch + 1
        else:
            epochs_no_improve += 1

        if epochs_no_improve == PATIENCE:
            print(f"Early stopping triggered after {epoch+1} epochs.")
            break
            
    return best_model_state_dict

def test_model(model, test_loader, best_model_state_dict):
    """Tests the model and returns the accuracy."""
    if best_model_state_dict:
        model.load_state_dict(best_model_state_dict)
    else:
        print("Warning: No best model state found. Testing with the model's final state.")
    
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    return accuracy

def main():
    """Main function to run the entire experiment."""
    results = {}

    for dataset_name in DATASETS:
        results[dataset_name] = {}
        train_loader, val_loader, test_loader, input_size, num_classes = load_and_prepare_data(dataset_name)

        for model_name, model_class in MODELS.items():
            model = model_class(input_size=input_size, hidden_size=64, output_size=num_classes).to(DEVICE)
            
            best_model_state_dict = train_model(model, train_loader, val_loader, model_name, dataset_name)
            
            # Re-initialize model for testing to ensure we load the best state
            test_model_instance = model_class(input_size=input_size, hidden_size=64, output_size=num_classes).to(DEVICE)
            test_accuracy = test_model(test_model_instance, test_loader, best_model_state_dict)
            
            print(f"--- Test Performance for {model_name} on {dataset_name} ---")
            print(f"Accuracy: {test_accuracy:.2f}%")
            
            results[dataset_name][model_name] = test_accuracy

    # Write results to file
    with open(RESULTS_FILE, 'w') as f:
        f.write("--- FINAL TEST ACCURACIES ---\n\n")
        for dataset_name, model_results in results.items():
            f.write(f"Dataset: {dataset_name}\n")
            for model_name, accuracy in model_results.items():
                f.write(f"  - {model_name}: {accuracy:.2f}%\n")
            f.write("\n")
    
    print(f"\nResults have been saved to {RESULTS_FILE}")

if __name__ == "__main__":
    main()
