# Spectral DeepLOB

This repository contains the implementation of the Spectral DeepLOB model for limit order book (LOB) data. The main test dataset for this project is the *FI-2010 dataset*, in line with the original [DeepLOB paper](https://arxiv.org/abs/1808.03668). Visit the [original GitHub repository of the DeepLOB project](https://github.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books) for additional information.

## Introduction

The Spectral DeepLOB model leverages a Spectral LSTM architecture to augment the performances of the standard DeepLOB model.

## How to use

This project uses `Python 3.13.5`. After cloning the repository, run the following command to install the required packages:

```bash
pip3 install -r requirements.txt
```

Then, run the `train.py` script to start training the model:

```bash
python train.py
```

If you wish to run the training in background on a linux system you can simply use the `run_train_in_background.sh` script:

```bash
./run_train_in_background.sh
```

just remember to grant execution privileges to the script if needed:

```bash
chmod +x run_train_in_background.sh
```

*Be careful:* There is an `os.environ['CUDA_VISIBLE_DEVICES']` line in both `train.py` and `test.py` scripts. Make sure to select the appropriate GPU device for your machine (usually 0 will be fine).

You can customize the training process and the model used by modifying the `config.yaml` file, where you can change parameters such as the learning rate, batch size, and number of epochs.

After training, you can evaluate the model's performance on the test set by running the `test.py` script:

```bash
python test.py
```
And you can also perform additional analysis on the results through the `data_analysis.py` script:

```bash
python data_analysis.py
```

Note also that the script `train_and_test_other_datasets.py` is present: it handles the training and testing of the model on various other datasets from the UCR/UEA archive. You can run it in a similar manner to `train.py`, and a background running shell script is also present, just remember to grant execution privileges to the script, if needed, with:

```bash
chmod +x run_other_datasets_in_background.sh
```

