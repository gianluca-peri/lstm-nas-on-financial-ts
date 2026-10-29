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

To populate the whole `global_results_folder` automatically (3 runs of every model, for every future window, one after the other) you can use the shell script `populate_all_results.sh`, which changes `config.yaml` on the fly and restores it at the end. Just launch it with `./populate_all_results.sh` (with the environment of the project active): it goes on by itself in the background (it survives the closing of the terminal) and writes its progress and any error in `populate_all_results_log.txt`. If the results folder does not exist it creates it, if it exists it only adds the missing runs, and if it is malformed it stops with an error in the log without doing anything. It takes many hours; when it is done, run `global_confidence_test.py` to make the plots of all the future windows.

## Notes

- Remember to create the global result folder, with the structure
    ```
    global_results_folder/
        future_window_10/
            model_name_1/
                run0/
                    train_log.txt
                    training_results/
                    test_results/
                    data_analysis_results/
                    global_confidence_test_results/
                run1/
                    ...
                ...
            model_name_2/
                run0/
                    ...
                ...
            ...
            global_confidence_test.png
        future_window_20/
            ...
        future_window_30/
            ...
        future_window_50/
            ...
        future_window_100/
            ...
        global_confidence_test.png
        global_confidence_test_zoom.png
    ```
    before running the `global_confidence_test.py` script. Each `future_window_<k>` folder contains the models trained with that prediction horizon (`future_window_class` 0, 1, 2, 3, 4 in `config.yaml` correspond to k = 10, 20, 30, 50, 100), and each `runN` folder contains the outputs of one training run (the log and the three folders produced by `train.py`, `test.py` and `data_analysis.py`, plus the `global_confidence_test_results` folder created by `global_confidence_test.py`). Not all the future windows, models and runs need to be present. The *model_names* should be choosen with care to not create confusion: in the plots a model is shown with the name, color and marker set for its folder name in `MODEL_STYLES` (at the top of `global_confidence_test.py`), or with its folder name and a default style if it is not listed there. The global script makes one image for each future window folder, saved inside it, and a single image with all the future windows (one row each), saved in the global result folder, together with a simpler zoomed image (`global_confidence_test_zoom.png`) with only the selective accuracy vs coverage plots of all the future windows side by side, with only the thresholds from `ZOOM_MIN_THRESHOLD` on and without the models in `ZOOM_EXCLUDED_MODELS` (by default from 0.6 and without the MLP); if a model has more than one run, it plots the mean over the runs, with the standard error of the mean as error (shaded areas, and error bars in the selective accuracy vs coverage plot). The plots use the names of the selective classification literature: the selective accuracy is the accuracy on the predictions above the confidence threshold, and the coverage is the fraction of test samples with a prediction above the threshold. The predictions of each run on the test set are computed only once and cached in its `global_confidence_test_results` folder (they are computed again only if the model of the run is newer than its cache), so the plots can be changed and made again quickly.

- Each of the 3 train or test scripts have at the beggining the line `os.environ["CUDA_VISIBLE_DEVICES"]=...` to specify which GPU to use. Change the number if you want to use a different GPU.
