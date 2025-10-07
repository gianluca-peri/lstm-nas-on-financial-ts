# Spectral DeepLOB

## Overview

This repository explores the new Spectral LSTM architecture in the context of financial time series forecasting; it tests the architecture and also compares it with the taylor-made, state-of-the-art, DeepLOB model.

The main test dataset for this project is the *FI-2010 dataset*, in line with the original [DeepLOB paper](https://arxiv.org/abs/1808.03668). Visit the [original GitHub repository of the DeepLOB project](https://github.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books) for additional information.

## How to use

1. Clone the repository:

   ```bash
   git clone <repository_url>
   cd <repository_name>
   ```
2. (Optional) Create and activate a virtual environment (e.g., using `venv` or `conda`).
3. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```
4. Run the training script with the desired configuration (specified in `config.yaml`):

   ```bash
   python train.py
   ```

If the training takes a long time you can also run the train script using the shell script `run_training_in_background.sh` (tested on linux systems).

After training the results will be saved in the folder specified in the `config.yaml`, you can then run the script `test.py` to evaluate the model on the test set. You can then also run `data_analysis.py` to plot important metrics.

If you plan to test multiple models you can then save the results in a subfolder of the `global_results_folder` specified in the `config.yaml`. If you do so then you can use the final `global_confidence_test.py` script to compare the results of multiple models, with confidence thresholding.
