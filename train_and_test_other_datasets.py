import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tslearn.datasets import UCR_UEA_datasets
import torch.nn as nn
import torch.optim as optim
from lib import models

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# List of datasets
dataset_names = [
    "ElectricDevices",
    "FordA",
    "FordB",
    "ECG5000",
    "HandOutlines",
    "StarLightCurves",
    "Wafer",
    "NonInvasiveFetalECGThorax1",
    "NonInvasiveFetalECGThorax2",
    "Phoneme",
    "Chinatown",
    "Crop",
    "GestureMidAirD1",
    "GestureMidAirD2",
    "GesturePebbleZ1",
    "GesturePebbleZ2"
]
results = []

for dataset_name in dataset_names:
    print(f"\nProcessing {dataset_name}...")


    # Load dataset
    try:
        X_train, y_train, X_test, y_test = UCR_UEA_datasets().load_dataset(dataset_name)
        if len(X_train.shape) == 2:
            X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
            X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    except Exception as e:
        print(f"Error loading {dataset_name}: {e}")
        continue

    # Split into train and validation
    print('Splitting into train and validation sets...')
    X_train_new, X_val, y_train_new, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, shuffle=True
    )

    # Remap all labels to contiguous indices based on training set
    unique_labels = np.unique(y_train_new)
    label_map = {label: idx for idx, label in enumerate(unique_labels)}
    y_train_new = np.vectorize(label_map.get)(y_train_new)
    y_val = np.vectorize(label_map.get)(y_val)
    y_test = np.vectorize(label_map.get)(y_test)

    # Preprocess
    print('Preprocessing data...')
    scaler = StandardScaler()
    n_samples_train, n_timesteps_train, n_features = X_train_new.shape
    X_train_reshaped = X_train_new.reshape(-1, n_features)
    scaler.fit(X_train_reshaped)
    X_train_scaled = scaler.transform(X_train_reshaped).reshape(n_samples_train, n_timesteps_train, n_features)

    n_samples_val, n_timesteps_val, _ = X_val.shape
    X_val_reshaped = X_val.reshape(-1, n_features)
    X_val_scaled = scaler.transform(X_val_reshaped).reshape(n_samples_val, n_timesteps_val, n_features)

    n_samples_test, n_timesteps_test, _ = X_test.shape
    X_test_reshaped = X_test.reshape(-1, n_features)
    X_test_scaled = scaler.transform(X_test_reshaped).reshape(n_samples_test, n_timesteps_test, n_features)

    # Create dataloaders
    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train_scaled), torch.LongTensor(y_train_new)),
        batch_size=32, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val_scaled), torch.LongTensor(y_val)),
        batch_size=32, shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_test_scaled), torch.LongTensor(y_test)),
        batch_size=32, shuffle=False
    )

    # Model parameters
    input_size = X_train.shape[2]
    hidden_size = 128
    num_classes = len(np.unique(y_train))
    learning_rate = 0.001
    num_epochs = 100
    patience = 10
    criterion = nn.CrossEntropyLoss()

    # Check for NaN/inf in data
    print("Checking for NaN/inf in training data...")
    if np.any(np.isnan(X_train_scaled)) or np.any(np.isinf(X_train_scaled)):
        print("Warning: NaN or inf values found in training data!")
        X_train_scaled = np.nan_to_num(X_train_scaled)

    print('Number of training examples:', X_train_scaled.shape[0])
    print('Number of validation examples:', X_val.shape[0])
    print('Number of test examples:', X_test.shape[0])

    # Define models and their names
    model_defs = [
        ("LSTM", models.SimpleLSTMClassifier(input_size, hidden_size, num_classes)),
        ("Spectral LSTM", models.SpectralLSTMClassifier(input_size, hidden_size, num_classes))
    ]
    accuracies = {}

    for model_name, model in model_defs:
        print(f"Training {model_name} model...")
        model = model.to(device)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None

        for epoch in range(num_epochs):
            # Training
            model.train()
            train_loss = 0.0
            for inputs, labels in train_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                outputs = model(inputs)

                if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                    print("NaN or inf detected in model outputs!")
                    print(f"Input stats - max: {inputs.max()}, min: {inputs.min()}, mean: {inputs.mean()}")
                    print(f"Output stats - max: {outputs.max()}, min: {outputs.min()}, mean: {outputs.mean()}")
                    raise ValueError("NaN/inf detected in model outputs")

                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)

            # Validation
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs = inputs.to(device)
                    labels = labels.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
            val_loss /= len(val_loader)

            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = model.state_dict()
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f'Early stopping at epoch {epoch+1}')
                    break

            print(f"{model_name} Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Patience left: {patience - patience_counter}")

        if best_state is not None:
            model.load_state_dict(best_state)

        # Evaluate
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        accuracy = 100 * correct / total
        accuracies[model_name] = accuracy

    print(f"{dataset_name}: LSTM Accuracy = {accuracies['LSTM']:.2f}%, Spectral LSTM Accuracy = {accuracies['Spectral LSTM']:.2f}%")
    results.append((dataset_name, accuracies['LSTM'], accuracies['Spectral LSTM']))

# Save results to a text file
with open("results_multiple_datasets.txt", "w") as f:
    f.write("Dataset\t\tLSTM Accuracy\tSpectral LSTM Accuracy\n")
    for name, lstm_acc, spectral_lstm_acc in results:
        f.write(f"{name}\t\t{lstm_acc:.2f}\t\t{spectral_lstm_acc:.2f}\n")
