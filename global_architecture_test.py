"""
This script analyses the architecture learned by the spectral models stored in the results folder (as in config.yaml), with the structure described in the README
(future_window_<k>/<model>/run<i>/). It makes two images, saved in the results folder, each one with a grid of histograms: one row for each future window and one
column for each spectral model in SPECTRAL_MODELS. Each histogram is computed for every run of the model (with the same bins), and the bars show the mean over the
runs of the number of hidden neurons in each bin, with the standard error of the mean over the runs as error bars (if there is more than one run). The multilayer
model has one histogram (with its own color) for each layer.
- global_architecture_test_eigenvalues.png: histograms of the modulus of the non linear eigenvalues |l2_j| (the ones initialized to 0) of the hidden nodes j of the gates.
- global_architecture_test_relevances.png: histograms of the relevances of the hidden nodes j of the gates. Given the direct space weights W21 (input -> hidden)
  and W32 (hidden -> output) of the gates, every path i -> j -> k from the input to the output has the weight gamma_ijk = |W21[j, i]| * |W32[k, j]|, and the relevance
  of the hidden node j is the sum of the gamma_ijk with the same j: R_j = sum_ik gamma_ijk = (sum_i |W21[j, i]|) * (sum_k |W32[k, j]|). The input of the gates includes
  the bias neuron (input of the LSTM, previous hidden state and bias, as in lib/spectral_lstms.py). Note that R_j = 0 if l2_j = 0, since W21[j, :] = -l2_j * varphi1[j, :].
The vertical axis of the histograms is in log scale.
Only the saved models are read (on the CPU), nothing is trained or tested.
"""

import os
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

# Spectral models analysed (folder name -> name in the plots), one column each
SPECTRAL_MODELS = {'spectrallstm': 'SLSTM', 'multilayerspectrallstm': '2-layer SLSTM'}

# Colors of the layers (Okabe-Ito colorblind safe palette): the single layer model has the color of the SLSTM in global_confidence_test.py
SINGLE_LAYER_COLOR = '#009E73'
LAYER_COLORS = ['#0072B2', '#E69F00', '#CC79A7']

# Style of the plots (as in global_confidence_test.py)
NUMBER_OF_BINS = 50
BORDER_WIDTH = 2.5
GRID_STYLE = {'color': '0.6', 'linewidth': 1.2}

# Loading the config
with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

# Defining a block of function useful for this script
#----------------------------------------------------------------------------------------------

def get_cells(model):
    """
    Returns the list of the spectral cells of the model (one for each layer).
    """
    return [model.lstm.cell] if hasattr(model.lstm, 'cell') else list(model.lstm.cells)

def get_cell_quantities(cell):
    """
    Returns the modulus of the non linear eigenvalues |l2_j| and the relevances R_j of the hidden nodes of a spectral cell.
    """
    with torch.no_grad():
        W21, W32, _ = cell.compute_spectral_weights()
        # gamma_ijk = |W21[j, i]| * |W32[k, j]|, summed over i and k (the 3d tensor is never built since the sum factorizes)
        relevances = W21.abs().sum(dim=1) * W32.abs().sum(dim=0)
    return cell.l2_diag.detach().abs().numpy(), relevances.numpy()

def get_model_quantities(model_path):
    """
    Returns, for each layer, the |l2_j| and the R_j of all the runs of a model (an array of shape (runs, hidden neurons) for each layer), or None if there are no trained runs.
    """
    eigenvalues, relevances = [], []
    for run_name in sorted(f for f in os.listdir(model_path) if os.path.isdir(os.path.join(model_path, f))):
        run_model_path = os.path.join(model_path, run_name, 'training_results', 'best_val_model_pytorch')
        if not os.path.exists(run_model_path):
            print(f"Model not found for {model_path}/{run_name}, skipping.")
            continue
        model = torch.load(run_model_path, weights_only=False, map_location='cpu')
        cells = get_cells(model)
        if len(eigenvalues) == 0:
            eigenvalues, relevances = [[] for _ in cells], [[] for _ in cells]
        for layer, cell in enumerate(cells):
            cell_eigenvalues, cell_relevances = get_cell_quantities(cell)
            eigenvalues[layer].append(cell_eigenvalues)
            relevances[layer].append(cell_relevances)

    if len(eigenvalues) == 0:
        return None
    return {'runs': len(eigenvalues[0]),
            'eigenvalues': [np.stack(values) for values in eigenvalues],
            'relevances': [np.stack(values) for values in relevances]}

def layer_colors(number_of_layers):
    return [SINGLE_LAYER_COLOR] if number_of_layers == 1 else LAYER_COLORS[:number_of_layers]

def make_image(quantities, quantity, xlabel, output_path):
    """
    Makes the grid of histograms (one row for each future window, one column for each spectral model) of the given quantity ('eigenvalues' or 'relevances').
    """
    future_windows = sorted({future_window for future_window, _ in quantities})
    fig, axes = plt.subplots(len(future_windows), len(SPECTRAL_MODELS), figsize=(8 * len(SPECTRAL_MODELS), 4.4 * len(future_windows)), squeeze=False)

    for row, future_window in zip(axes, future_windows):
        for ax, model_name in zip(row, SPECTRAL_MODELS):
            q = quantities.get((future_window, model_name))
            if q is None:
                ax.set_axis_off()
                continue
            values = q[quantity]
            # The same bins for all the runs and all the layers of the subplot, from 0 (both quantities are non negative) to the largest value
            bins = np.linspace(0, max(layer_values.max() for layer_values in values), NUMBER_OF_BINS + 1)
            centers, width = (bins[:-1] + bins[1:]) / 2, bins[1] - bins[0]
            for layer, (layer_values, color) in enumerate(zip(values, layer_colors(len(values)))):
                # Histogram of each run, then mean and standard error of the mean over the runs of the number of hidden neurons in each bin
                counts = np.array([np.histogram(run_values, bins=bins)[0] for run_values in layer_values])
                mean_counts = counts.mean(axis=0)
                ax.bar(centers, mean_counts, width=width, color=color, alpha=0.6 if len(values) > 1 else 1, edgecolor='black', linewidth=0.6)
                if q['runs'] > 1:
                    sem_counts = counts.std(axis=0, ddof=1) / np.sqrt(q['runs'])
                    # Error bars only on the non empty bins, darker than the bars and shifted a bit for each layer, so that the ones of different layers do not overlap
                    shown = mean_counts > 0
                    offset = (layer - (len(values) - 1) / 2) * width / 3
                    ax.errorbar(centers[shown] + offset, mean_counts[shown], yerr=sem_counts[shown], fmt='none', ecolor=0.6 * np.array(to_rgb(color)), elinewidth=1.2, capsize=2)
            # Log scale, down to a bit less than the smallest non zero mean (one hidden neuron in one run); a lower error bar reaching 0 goes to the bottom of the plot
            ax.set_yscale('log')
            ax.set_ylim(bottom=0.5 / q['runs'])
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.grid(**GRID_STYLE)
            ax.set_axisbelow(True)
            ax.tick_params(width=BORDER_WIDTH, length=7, color='black')
            for spine in ax.spines.values():
                spine.set_linewidth(BORDER_WIDTH)
                spine.set_color('black')
        row[0].set_ylabel('# hidden neurons')
        row[0].annotate(f'$k = {future_window}$', xy=(0, 0.5), xycoords='axes fraction', xytext=(-135, 0), textcoords='offset points', rotation=90, va='center', ha='center', fontsize=36)

    for ax, model_label in zip(axes[0], SPECTRAL_MODELS.values()):
        ax.set_title(model_label, fontsize=34, pad=15)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    fig.align_ylabels(axes[:, 0])

    # A single legend with the colors of the layers
    max_layers = max(len(q[quantity]) for q in quantities.values())
    handles = [Patch(facecolor=SINGLE_LAYER_COLOR, edgecolor='black', label='SLSTM')]
    handles += [Patch(facecolor=color, edgecolor='black', alpha=0.6, label=f'2-layer SLSTM, layer {layer + 1}') for layer, color in enumerate(layer_colors(max(max_layers, 2)))]
    fig.tight_layout(rect=(0.04, 0.04, 1, 1), h_pad=2.5, w_pad=2.5)
    # The legend is centered on the panels (not on the figure, which has the k annotations on the left)
    center = (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1) / 2
    legend = fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(center, 0.03), ncol=len(handles), handlelength=1.5, columnspacing=1.2, fancybox=False, edgecolor='black', framealpha=1)
    legend.get_frame().set_linewidth(BORDER_WIDTH)

    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot to {output_path}")

#----------------------------------------------------------------------------------------------

# Setting the results folder according to config.yaml
results_folder = config['global_results_folder_path']

# Handling the case where the results folder does not exist
if not os.path.exists(results_folder):
    raise Exception(f"Results folder '{results_folder}' does not exist. Exiting.")

# Future window folders present in the results folder, sorted by horizon
window_folders = sorted((f for f in os.listdir(results_folder) if f.startswith('future_window_') and os.path.isdir(os.path.join(results_folder, f))), key=lambda f: int(f.split('_')[-1]))

# Reading |l2_j| and R_j of every spectral model of every future window: (future window, model) -> quantities
quantities = {}
for window_folder in window_folders:
    future_window = int(window_folder.split('_')[-1])
    for model_name in SPECTRAL_MODELS:
        model_path = os.path.join(results_folder, window_folder, model_name)
        if not os.path.isdir(model_path):
            continue
        q = get_model_quantities(model_path)
        if q is None:
            print(f"No trained runs found for {window_folder}/{model_name}, skipping.")
            continue
        quantities[(future_window, model_name)] = q
        for layer, (eigenvalues, relevances) in enumerate(zip(q['eigenvalues'], q['relevances'])):
            print(f"{window_folder}/{model_name} layer {layer + 1}: {q['runs']} runs, {eigenvalues.shape[1]} hidden neurons per run, "
                  f"median |l2| {np.median(eigenvalues):.2e}, max |l2| {eigenvalues.max():.2e}, median R {np.median(relevances):.2e}, max R {relevances.max():.2e}")

if len(quantities) == 0:
    raise Exception(f"No trained spectral models found in '{results_folder}'. Exiting.")

# Pyplot specs: Times-like font (as in the IEEE papers), as in global_confidence_test.py, and big font sizes, so that the grid of histograms is readable
plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 28, 'axes.labelsize': 32, 'axes.labelpad': 10, 'xtick.labelsize': 27, 'ytick.labelsize': 27, 'legend.fontsize': 28
})

make_image(quantities, 'eigenvalues', 'Eigenvalue norm', os.path.join(results_folder, 'global_architecture_test_eigenvalues.png'))
make_image(quantities, 'relevances', 'Relevance', os.path.join(results_folder, 'global_architecture_test_relevances.png'))
