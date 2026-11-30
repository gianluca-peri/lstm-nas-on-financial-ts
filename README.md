# Spectral LSTM for Financial Time Series Forecasting

## Overview

This repository explores the new Spectral LSTM architecture in the context of financial time series forecasting; it tests the architecture and also compares it with the taylor-made, state-of-the-art, DeepLOB model.

The main test dataset for this project is the *FI-2010 dataset*, in line with the original [DeepLOB paper](https://arxiv.org/abs/1808.03668). Visit the [original GitHub repository of the DeepLOB project](https://github.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books) for additional information.

## Installation

1. Clone the repository:

   ```bash
   git clone <repository_url>
   cd <repository_name>
   ```
2. Create and activate a conda environment (the code is tested with Python 3.13):

   ```bash
   conda create -n deeplob python=3.13
   conda activate deeplob
   ```
3. Install PyTorch 2.8.0 with the build for your hardware (pick the CUDA version supported by your driver, see the [PyTorch install page](https://pytorch.org/get-started/previous-versions/)), for example:

   ```bash
   # NVIDIA GPU with CUDA 12.6 (the setup used for the results)
   pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
   # NVIDIA GPU with CUDA 12.8
   pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
   # CPU only (set use_gpu: false in config.yaml)
   pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
   ```
4. Install the other dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

All the settings (model, prediction horizon, training hyperparameters, folders) are in `config.yaml`.

### A single run

```bash
python train.py          # trains the model of config.yaml (downloads FI-2010 in data/ the first time)
python test.py           # evaluates the best model on the test set
python data_analysis.py  # plots the loss curves (and the eigenvalues, for the spectral models)
```

The outputs go in `training_results/`, `test_results/` and `data_analysis_results/`, and are overwritten by the next run. For a long training, `./run_train_in_background.sh` runs `train.py` in the background, with its log in `train_log.txt`.

### All the results

```bash
./populate_all_results.sh
```

It trains, tests and analyses 10 runs of every model, for every prediction horizon k (10, 20, 30, 50, 100), one after the other, and saves each run in the results folder (`Results/`, see below). It runs in the background, survives the closing of the terminal, and logs progress and errors in `populate_all_results_log.txt`. Runs already present are skipped, so it can be relaunched to resume. It takes many hours.

Then, to compare the models:

```bash
python global_confidence_test.py     # selective accuracy and coverage vs confidence threshold, all models and horizons
python global_architecture_test.py   # eigenvalues and relevances learned in the gates of the spectral models
python acc_table_maker.py -ct 80     # tables of selective accuracy and coverage at a threshold (here 0.8)
```

The selective accuracy is the accuracy on the predictions whose confidence (max softmax probability) is above the threshold, the coverage is the fraction of such predictions. All values are mean ± standard error over the runs.

### Results folder

```
Results/
    future_window_<k>/
        <model>/
            run<i>/
                train_log.txt
                training_results/                 # best model and losses per epoch (csv)
                test_results/                     # test accuracy and classification report
                data_analysis_results/            # loss and eigenvalue plots
                global_confidence_test_results/   # cached test predictions
    global_confidence_test.png
    global_confidence_test_zoom.png
    global_architecture_test_eigenvalues.png
    global_architecture_test_relevances.png
```

The test predictions of each run are computed once by `global_confidence_test.py` and cached (recomputed only if the model is newer), so the plots and tables can be remade quickly. Every model in the results folder must be listed in `MODEL_STYLES` of `global_confidence_test.py` and in `MODEL_LABELS` of `acc_table_maker.py`.

## Code map

```
config.yaml                    all the settings
train.py, test.py              training and test of a single run
data_analysis.py               plots of a single run
populate_all_results.sh        all the runs of all the models
global_confidence_test.py      confidence thresholding comparison of all the models
global_architecture_test.py    architecture learned by the spectral models
acc_table_maker.py             tables of the confidence test at one threshold
lib/
    datasets.py                FI-2010 dataset
    spectral_lstms.py          Spectral LSTM cell and layers
    models.py                  the models (MLP, LSTM, Spectral LSTM, DeepLOB)
    trainings.py               training loop, early stopping, spectral regularization
    evaluation.py              test predictions, selective accuracy and coverage, eigenvalues and relevances
    plotting.py                all the plots
```

## Notes

- `train.py`, `test.py` and `global_confidence_test.py` select the GPU with the line `os.environ['CUDA_VISIBLE_DEVICES'] = ...` at the beginning. Change the number to use a different GPU.
