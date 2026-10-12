#!/bin/bash

# Populates the results folder (global_results_folder_path of config.yaml) with NUMBER_OF_RUNS training runs of every model in MODELS,
# for every future window, with the structure <results folder>/future_window_<k>/<model>/run<i>/ described in the README.
# - If the results folder does not exist, it is created with this structure and populated entirely.
# - If it exists and is well formed, only the missing runs are done (the existing ones are left untouched).
# - If it exists but is malformed, nothing is done and an error is raised.
# Just launch it (./populate_all_results.sh, with the environment of the project active): it goes on by itself in the background
# (ignoring the hangup signal, like nohup in run_train_in_background.sh, so it survives the closing of the terminal), writing its
# progress and any error in LOG_FILE.
# The runs are done one after the other: each one is trained (same command as run_train_in_background.sh, but waiting for it to
# finish, since all the runs share the same output folders), tested and analysed, and then all its outputs are moved to its run folder.
# config.yaml is changed on the fly (model and future_window_class) and restored at the end.
# When it is done, run global_confidence_test.py to make the plots of all the future windows.

MODELS="mlp lstm multilayerlstm spectrallstm multilayerspectrallstm deeplob"
NUMBER_OF_RUNS=10
FUTURE_WINDOWS=(10 20 30 50 100) # future window of each future_window_class (0, 1, 2, 3, 4) of config.yaml
LOG_FILE=populate_all_results_log.txt

REPO=$(cd "$(dirname "$0")" && pwd)
cd "$REPO"
RESULTS_FOLDER=$(grep "^global_results_folder_path:" config.yaml | sed -E "s/^[^']*'([^']*)'.*/\1/")
shopt -s nullglob

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG_FILE"
}

# Returns an error if the results folder does not have the expected structure
check_results_folder() {
    for window in "$RESULTS_FOLDER"/*; do
        [[ "$(basename "$window")" == "global_confidence_test.png" ]] && continue
        [[ -d "$window" && " ${FUTURE_WINDOWS[*]/#/future_window_} " == *" $(basename "$window") "* ]] || { log "ERROR: unexpected element $window"; return 1; }
        for model in "$window"/*; do
            [[ "$(basename "$model")" == "global_confidence_test.png" ]] && continue
            [[ -d "$model" ]] || { log "ERROR: unexpected element $model"; return 1; }
            for run in "$model"/*; do
                [[ -d "$run" && "$(basename "$run")" =~ ^run[0-9]+$ ]] || { log "ERROR: unexpected element $run"; return 1; }
                for output in train_log.txt training_results test_results data_analysis_results; do
                    [[ -e "$run/$output" ]] || { log "ERROR: $run is incomplete (missing $output)"; return 1; }
                done
            done
        done
    done
}

main() {
    # Checking (or creating) the results folder
    if [[ ! -e "$RESULTS_FOLDER" ]]; then
        for window in "${FUTURE_WINDOWS[@]}"; do
            for model in $MODELS; do mkdir -p "$RESULTS_FOLDER/future_window_$window/$model"; done
        done
        log "Results folder '$RESULTS_FOLDER' not found, created with the future window and model folders"
    else
        check_results_folder || { log "ERROR: results folder '$RESULTS_FOLDER' is malformed, nothing done"; exit 1; }
        log "Results folder '$RESULTS_FOLDER' already present and well formed, only the missing runs will be done"
    fi

    # The original config.yaml is restored when the population ends
    cp config.yaml config.yaml.backup
    trap 'mv config.yaml.backup config.yaml' EXIT

    for class in "${!FUTURE_WINDOWS[@]}"; do
        for model in $MODELS; do
            for ((run = 0; run < NUMBER_OF_RUNS; run++)); do
                run_folder="$RESULTS_FOLDER/future_window_${FUTURE_WINDOWS[$class]}/$model/run$run"
                [[ -e "$run_folder" ]] && continue

                log "Started $run_folder"
                sed -i -E "s/^model: '[a-z]+'/model: '$model'/; s/^future_window_class: [0-9]/future_window_class: $class/" config.yaml

                python3 -u train.py > train_log.txt 2>&1 || { log "ERROR: train.py failed for $run_folder, see train_log.txt"; exit 1; }
                python3 test.py > /dev/null 2>&1 || { log "ERROR: test.py failed for $run_folder"; exit 1; }
                python3 data_analysis.py > /dev/null 2>&1 || { log "ERROR: data_analysis.py failed for $run_folder"; exit 1; }

                mkdir -p "$run_folder"
                mv train_log.txt training_results test_results data_analysis_results "$run_folder/"
                log "Done $run_folder, $(grep 'Accuracy score' "$run_folder/test_results/results.txt")"
            done
        done
    done

    log "All runs done, now run global_confidence_test.py"
}

# Like nohup: the population goes on in the background ignoring the hangup signal, so it survives the closing of the terminal
( trap '' HUP; main ) > /dev/null 2>&1 < /dev/null &
echo "Population started in the background (PID $!), progress and errors in $LOG_FILE"
