import os
import shutil
import yaml
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report

from lib import Dataset

os.environ['CUDA_VISIBLE_DEVICES'] = '1'

with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

if os.path.exists(config['test_results_folder_path']):
    shutil.rmtree(config['test_results_folder_path'])

os.makedirs(config['test_results_folder_path'])

if config['use_gpu']:
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print('Using GPU')
    else:
        raise Exception('No GPU found. Exiting.')
else:
    device = torch.device('cpu')
    print('Using CPU')

data = np.loadtxt(os.path.join(config['data_folder_path'], 'Test_Dst_NoAuction_DecPre_CF_7.txt'))

dataset_test = Dataset(data=data, k=config['future_window_class'], T=100)

print('Number of elements in the test dataset:', len(dataset_test))

number_of_0_classes = sum(1 for _, target in dataset_test if target == 0)
number_of_1_classes = sum(1 for _, target in dataset_test if target == 1)
number_of_2_classes = sum(1 for _, target in dataset_test if target == 2)
print('Number of 0 classes in the test dataset:', number_of_0_classes)
print('Number of 1 classes in the test dataset:', number_of_1_classes)
print('Number of 2 classes in the test dataset:', number_of_2_classes)  

test_loader = torch.utils.data.DataLoader(dataset=dataset_test, batch_size=config['batch_size'], shuffle=False)

model = torch.load(os.path.join(config['training_results_folder_path'], 'best_val_model_pytorch'), weights_only=False)
model.to(device)
model.eval()

all_targets = []
all_predictions = []
target_names = ['class 0', 'class 1', 'class 2']

for inputs, targets in tqdm(test_loader, desc="Testing"):
    # Move to GPU
    inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)

    # Forward pass
    outputs = model(inputs)
    
    # Get prediction
    # torch.max returns both max and argmax
    _, predictions = torch.max(outputs, 1)

    all_targets.append(targets.cpu().numpy())
    all_predictions.append(predictions.cpu().numpy())

all_targets = np.concatenate(all_targets)    
all_predictions = np.concatenate(all_predictions)  

print(f'\nAccuracy score:\n{accuracy_score(all_targets, all_predictions)}')
print(f'\nClassification report:\n\n{classification_report(all_targets, all_predictions, target_names=target_names, digits=4)}')

# Write all the results in a txt file in the test folder path
with open(os.path.join(config['test_results_folder_path'], 'results.txt'), 'w') as f:
    f.write('Test results\n')
    f.write('================\n')
    f.write(f'Number of elements in the dataset: {len(dataset_test)}\n')
    f.write(f'Accuracy score: {accuracy_score(all_targets, all_predictions)}\n')
    f.write(f'Classification report:\n\n{classification_report(all_targets, all_predictions, target_names=target_names, digits=4)}\n')
