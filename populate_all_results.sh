#!/bin/bash

# Fills the results folder (global_results_folder_path of config.yaml) with NUMBER_OF_RUNS runs of every model in MODELS,
# for every future window: <results folder>/future_window_<k>/<model>/run<i>/.
#
# Usage: ./populate_all_results.sh (with the project environment active). It runs in the background, survives the closing of the terminal, and writes progress and errors in LOG_FILE.
#
# - Runs already present are skipped, so the script can be relaunched to resume or to add runs.
# - Before starting it checks the results folder, and stops if something is wrong (e.g. an incomplete run).
# - Each run sets model and future_window_class in config.yaml, then runs train.py, test.py and data_analysis.py,
#   and moves their outputs into the run folder. config.yaml is restored at the end.
#
# When it is done, run global_confidence_test.py and global_architecture_test.py.

MODELS="mlp lstm multilayerlstm spectrallstm multilayerspectrallstm deeplob"
NUMBER_OF_RUNS=10
FUTURE_WINDOWS=(10 20 30 50 100) # future window of each future_window_class (0, 1, 2, 3, 4) of config.yaml
LOG_FILE=populate_all_results_log.txt

# Working from the repo folder, reading the results folder from config.yaml
REPO=$(cd "$(dirname "$0")" && pwd)
cd "$REPO"
RESULTS_FOLDER=$(grep "^global_results_folder_path:" config.yaml | sed -E "s/^[^']*'([^']*)'.*/\1/")
shopt -s nullglob # an empty folder gives an empty loop

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG_FILE"
}

# Returns an error if the results folder contains something unexpected:
# only future_window_<k> folders (plus the .png images of the global scripts), then model folders, then complete run<i> folders
check_results_folder() {
    for window in "$RESULTS_FOLDER"/*; do
        [[ "$window" == *.png ]] && continue
        [[ -d "$window" && " ${FUTURE_WINDOWS[*]/#/future_window_} " == *" $(basename "$window") "* ]] || { log "ERROR: unexpected element $window"; return 1; }
        for model in "$window"/*; do
            [[ -d "$model" ]] || { log "ERROR: unexpected element $model"; return 1; }
            for run in "$model"/*; do
                [[ -d "$run" && "$(basename "$run")" =~ ^run[0-9]+$ ]] || { log "ERROR: unexpected element $run"; return 1; }
                # A run is complete if it has all the outputs of train.py, test.py and data_analysis.py
                for output in train_log.txt training_results test_results data_analysis_results; do
                    [[ -e "$run/$output" ]] || { log "ERROR: $run is incomplete (missing $output)"; return 1; }
                done
            done
        done
    done
}

main() {
    # Creating the results folder if missing, otherwise checking it
    if [[ ! -e "$RESULTS_FOLDER" ]]; then
        for window in "${FUTURE_WINDOWS[@]}"; do
            for model in $MODELS; do mkdir -p "$RESULTS_FOLDER/future_window_$window/$model"; done
        done
        log "Results folder '$RESULTS_FOLDER' not found, created with the future window and model folders"
    else
        check_results_folder || { log "ERROR: results folder '$RESULTS_FOLDER' is malformed, nothing done"; exit 1; }
        log "Results folder '$RESULTS_FOLDER' already present and well formed, only the missing runs will be done"
    fi

    # config.yaml is restored on exit, also after an error
    cp config.yaml config.yaml.backup
    trap 'mv config.yaml.backup config.yaml' EXIT

    # One run at a time: all the runs write in the same output folders (training_results, test_results, ...)
    for class in "${!FUTURE_WINDOWS[@]}"; do
        for model in $MODELS; do
            for ((run = 0; run < NUMBER_OF_RUNS; run++)); do
                run_folder="$RESULTS_FOLDER/future_window_${FUTURE_WINDOWS[$class]}/$model/run$run"
                [[ -e "$run_folder" ]] && continue # already done

                log "Started $run_folder"
                # Selecting model and future window in config.yaml
                sed -i -E "s/^model: '[a-z]+'/model: '$model'/; s/^future_window_class: [0-9]/future_window_class: $class/" config.yaml

                python3 -u train.py > train_log.txt 2>&1 || { log "ERROR: train.py failed for $run_folder, see train_log.txt"; exit 1; }
                python3 test.py > /dev/null || { log "ERROR: test.py failed for $run_folder, error above"; exit 1; }
                python3 data_analysis.py > /dev/null || { log "ERROR: data_analysis.py failed for $run_folder, error above"; exit 1; }

                # Moving the outputs into the run folder
                mkdir -p "$run_folder"
                mv train_log.txt training_results test_results data_analysis_results "$run_folder/"
                log "Done $run_folder, $(grep 'Accuracy score' "$run_folder/test_results/results.txt")"
            done
        done
    done

    log "All runs done, now run global_confidence_test.py and global_architecture_test.py"
}

# Running main in the background, ignoring the hangup signal (like nohup), so it survives the closing of the terminal.
# Standard output is discarded, errors go to LOG_FILE (standard input is already /dev/null for background commands of a script)
( trap '' HUP; main ) > /dev/null 2>> "$LOG_FILE" &
echo "Population started in the background (PID $!), progress and errors in $LOG_FILE"
