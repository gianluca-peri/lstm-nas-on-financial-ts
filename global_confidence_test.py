import os
import yaml
import torch
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F

from lib import Dataset

os.environ['CUDA_VISIBLE_DEVICES'] = '1'

with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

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

test_loader = torch.utils.data.DataLoader(dataset=dataset_test, batch_size=config['batch_size'], shuffle=False)

results = []
confidence_threshold = 0.9
results_folder = 'Results'

model_folders = [f for f in os.listdir(results_folder) if os.path.isdir(os.path.join(results_folder, f))]

for model_name in model_folders:
    print(f"Testing model: {model_name}")
    model_path = os.path.join(results_folder, model_name, 'training_results', 'best_val_model_pytorch')
    
    if not os.path.exists(model_path):
        print(f"Model not found for {model_name}, skipping.")
        continue

    model = torch.load(model_path, weights_only=False)
    model.to(device)
    model.eval()

    all_targets = []
    confident_predictions = []
    confident_targets = []
    
    num_predictions = 0

    for inputs, targets in tqdm(test_loader, desc=f"Testing {model_name}"):
        inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)

        outputs = model(inputs)
        probabilities = F.softmax(outputs, dim=1)
        
        max_probs, predictions = torch.max(probabilities, 1)
        
        confident_mask = max_probs > confidence_threshold
        
        if confident_mask.sum() > 0:
            confident_predictions.append(predictions[confident_mask].cpu().numpy())
            confident_targets.append(targets[confident_mask].cpu().numpy())
        
        num_predictions += confident_mask.sum().item()

    if len(confident_predictions) > 0:
        confident_predictions = np.concatenate(confident_predictions)
        confident_targets = np.concatenate(confident_targets)
        accuracy = np.mean(confident_predictions == confident_targets)
    else:
        accuracy = 0

    action_fraction = num_predictions / len(dataset_test)
    
    results.append({
        'model': model_name,
        'accuracy': accuracy,
        'action_fraction': action_fraction
    })

print("\n--- Global Confidence Test Results ---")
print(f"Confidence Threshold: {confidence_threshold}\n")
print("{:<25} | {:<15} | {:<20}".format("Model", "Accuracy", "Action Fraction"))
print("-" * 65)
for result in results:
    print("{:<25} | {:<15.4f} | {:<20.4f}".format(result['model'], result['accuracy'], result['action_fraction']))
