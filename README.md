# Spectral DeepLOB

## Introduction

## How to use

After cloning the repository, run the following command to install the required packages:

```bash
pip install -r requirements.txt
```

Then, run the `train.py` script to start training the model:

```bash
python train.py
```

*Be careful:* There is an `os.environ['CUDA_VISIBLE_DEVICES']` line in both `train.py` and `test.py` scripts. Make sure to select the appropriate GPU device for your machine (usually 0 will be fine).

You can customize the training process by modifying the `config.yaml` file, where you can change parameters such as the learning rate, batch size, and number of epochs.