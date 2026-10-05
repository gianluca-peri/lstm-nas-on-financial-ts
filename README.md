# Spectral LSTM for Financial Time Series Forecasting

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

If the training takes a long time you can also run the train script using the shell script `run_train_in_background.sh` (tested on linux systems, remember to give it execution permissions with `chmod +x run_train_in_background.sh`).

After training the results will be saved in the folder specified in the `config.yaml`, you can then run the script `test.py` to evaluate the model on the test set. You can then also run `data_analysis.py` to plot important metrics.

If you plan to test multiple models you can then save the results in a subfolder of the `global_results_folder` specified in the `config.yaml`. If you do so then you can use the final `global_confidence_test.py` script to compare the results of multiple models, with confidence thresholding.

## Notes

- Remember to create the global result folder, with the structure
    ```
    global_results_folder/
        model_name_1/
            run0/
                train_log.txt
                training_results/
                test_results/
                data_analysis_results/
            run1/
                ...
            ...
        model_name_2/
            run0/
                ...
            ...
        ...
    ```
    before running the `global_confidence_test.py` script. Each `runN` folder contains the outputs of one training run (the log and the three folders produced by `train.py`, `test.py` and `data_analysis.py`). The *model_names* should be choosen with care to not create confusion. If a model has more than one run, the global script plots the mean over the runs, with the standard deviation over the runs as error (shaded areas, and error bars in the accuracy vs action fraction plot).

- Each of the 3 train or test scripts have at the beggining the line `os.environ["CUDA_VISIBLE_DEVICES"]=...` to specify which GPU to use. Change the number if you want to use a different GPU.
