"""
This module contains direct space LSTM implementations (so normal, non-spectral). These are then used to define the models in models.py.
"""

import torch
from torch import nn

class SimpleLSTMCell(nn.Module):
    """
    A simple implementation of a Long Short-Term Memory (LSTM) cell.

    This class defines the forward pass for a single LSTM cell, which can be
    used as a building block for a full LSTM layer. It does not use the
    built-in `nn.LSTM` or `nn.LSTMCell` from PyTorch, allowing inspection and modding.
    """
    def __init__(self, input_size, hidden_size):
        """
        Initializes the SimpleLSTMCell.

        Args:
            input_size (int): The number of expected features in the input `x`.
            hidden_size (int): The number of features in the hidden state `h`.
        """
        super(SimpleLSTMCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # All gates (input, forget, cell, output) can be computed in one
        # matrix multiplication for efficiency. We create a single linear
        # layer that maps the concatenated input and hidden state to a
        # vector four times the size of the hidden state.
        self.gates = nn.Linear(input_size + hidden_size, hidden_size * 4)

    def forward(self, x, states):
        """
        Defines the forward pass of the LSTM cell.
        """
        h_prev, c_prev = states
        combined = torch.cat((x, h_prev), dim=1)
        all_gates = self.gates(combined)
        i, f, g, o = torch.chunk(all_gates, 4, dim=1)

        i_t = torch.sigmoid(i)
        f_t = torch.sigmoid(f)
        g_t = torch.tanh(g)
        o_t = torch.sigmoid(o)

        c_next = (f_t * c_prev) + (i_t * g_t)
        h_next = o_t * torch.tanh(c_next)

        return h_next, c_next

class SimpleLSTM(nn.Module):
    """
    A simple implementation of a full LSTM layer.

    This class wraps the SimpleLSTMCell to process an entire sequence of data.
    It includes the `batch_first` option to control the dimension order of the
    input and output tensors.
    """
    def __init__(self, input_size, hidden_size, batch_first=False):
        """
        Initializes the SimpleLSTM layer.

        Args:
            input_size (int): The number of expected features in the input `x`.
            hidden_size (int): The number of features in the hidden state `h`.
            batch_first (bool): If True, then the input and output tensors are
                                provided as (batch, seq, feature). Default: False
                                (seq, batch, feature).
        """
        super(SimpleLSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.batch_first = batch_first
        self.cell = SimpleLSTMCell(input_size, hidden_size)

    def forward(self, x, initial_states=None):
        """
        Defines the forward pass of the LSTM layer.
        """
        # 1. Determine sequence length and batch size from input tensor
        if self.batch_first:
            # Input shape: (batch_size, seq_len, input_size)
            # We permute to (seq_len, batch_size, input_size) for easier iteration
            x = x.permute(1, 0, 2)

        seq_len, batch_size, _ = x.shape

        # 2. Initialize hidden and cell states if not provided
        if initial_states is None:
            h_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
            c_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
        else:
            h_t, c_t = initial_states

        # 3. Loop through the sequence and apply the cell
        outputs = []
        for t in range(seq_len):
            # Pass the input for the current time step and the current states
            h_t, c_t = self.cell(x[t], (h_t, c_t))
            outputs.append(h_t)

        # 4. Stack the outputs and format the final output tensor
        outputs = torch.stack(outputs, dim=0) # Shape: (seq_len, batch_size, hidden_size)

        if self.batch_first:
            # Permute back to (batch_size, seq_len, hidden_size)
            outputs = outputs.permute(1, 0, 2)

        return outputs, (h_t, c_t)
    
class MLPLSTMCell(nn.Module):
    """
    A simple implementation of a MLP LSTM cell.
    This inserts a non-linearity in the gates, simply in direct space.
    """
    def __init__(self, input_size, hidden_size):
        """
        Initializes the MLPLSTMCell.

        Args:
            input_size (int): The number of expected features in the input `x`.
            hidden_size (int): The number of features in the hidden state `h`.
        """
        super(MLPLSTMCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.relu = nn.ReLU()

        # Here is the non-linearity insertion
        self.gates = nn.Sequential(
            nn.Linear(input_size + hidden_size, hidden_size * 8),
            nn.Sigmoid(),
            nn.Linear(hidden_size * 8, hidden_size * 4)
        )

    def forward(self, x, states):
        """
        Defines the forward pass of the LSTM cell.
        """
        h_prev, c_prev = states
        combined = torch.cat((x, h_prev), dim=1)
        all_gates = self.gates(combined)
        i, f, g, o = torch.chunk(all_gates, 4, dim=1)

        i_t = torch.sigmoid(i)
        f_t = torch.sigmoid(f)
        g_t = torch.tanh(g)
        o_t = torch.sigmoid(o)

        c_next = (f_t * c_prev) + (i_t * g_t)
        h_next = o_t * torch.tanh(c_next)

        return h_next, c_next
    
class MLPLSTM(nn.Module):
    """
    A simple implementation of a full MLPLSTM.
    It simply wraps the MLPLSTMCell to process an entire sequence of data (instead of using the SimpleLSTMCell).
    """
    def __init__(self, input_size, hidden_size, batch_first=False):
        """
        Initializes the MLPLSTM layer.

        Args:
            input_size (int): The number of expected features in the input `x`.
            hidden_size (int): The number of features in the hidden state `h`.
            batch_first (bool): If True, then the input and output tensors are
                                provided as (batch, seq, feature). Default: False
                                (seq, batch, feature).
        """
        super(MLPLSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.batch_first = batch_first
        self.cell = MLPLSTMCell(input_size, hidden_size)

    def forward(self, x, initial_states=None):
        """
        Defines the forward pass of the LSTM layer.
        """
        # 1. Determine sequence length and batch size from input tensor
        if self.batch_first:
            # Input shape: (batch_size, seq_len, input_size)
            # We permute to (seq_len, batch_size, input_size) for easier iteration
            x = x.permute(1, 0, 2)

        seq_len, batch_size, _ = x.shape

        # 2. Initialize hidden and cell states if not provided
        if initial_states is None:
            h_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
            c_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
        else:
            h_t, c_t = initial_states


        # 3. Loop through the sequence and apply the cell
        outputs = []
        for t in range(seq_len):
            # Pass the input for the current time step and the current states
            h_t, c_t = self.cell(x[t], (h_t, c_t))
            outputs.append(h_t)

        # 4. Stack the outputs and format the final output tensor
        outputs = torch.stack(outputs, dim=0) # Shape: (seq_len, batch_size, hidden_size)

        if self.batch_first:
            # Permute back to (batch_size, seq_len, hidden_size)
            outputs = outputs.permute(1, 0, 2)

        return outputs, (h_t, c_t)

class LayerNormLSTMCell(nn.Module):
    """
    A LSTM cell with a LayerNorm on the gates pre-activations.
    It is the direct space counterpart of the SpectralLSTMCell with l2 = 0 (same linear map with bias, same gate LayerNorm),
    so it is the fair baseline to measure what the spectral non-linearity adds.
    """
    def __init__(self, input_size, hidden_size):
        """
        Initializes the LayerNormLSTMCell.

        Args:
            input_size (int): The number of expected features in the input `x`.
            hidden_size (int): The number of features in the hidden state `h`.
        """
        super(LayerNormLSTMCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.gates = nn.Linear(input_size + hidden_size, hidden_size * 4)
        self.layer_norm = nn.LayerNorm(hidden_size * 4)

    def forward(self, x, states):
        """
        Defines the forward pass of the LSTM cell.
        """
        h_prev, c_prev = states
        combined = torch.cat((x, h_prev), dim=1)
        all_gates = self.layer_norm(self.gates(combined))
        i, f, g, o = torch.chunk(all_gates, 4, dim=1)

        i_t = torch.sigmoid(i)
        f_t = torch.sigmoid(f)
        g_t = torch.tanh(g)
        o_t = torch.sigmoid(o)

        c_next = (f_t * c_prev) + (i_t * g_t)
        h_next = o_t * torch.tanh(c_next)

        return h_next, c_next

class LayerNormLSTM(nn.Module):
    """
    A full LSTM layer made of LayerNormLSTMCell (same loop as SimpleLSTM).
    """
    def __init__(self, input_size, hidden_size, batch_first=False):
        """
        Initializes the LayerNormLSTM layer.

        Args:
            input_size (int): The number of expected features in the input `x`.
            hidden_size (int): The number of features in the hidden state `h`.
            batch_first (bool): If True, then the input and output tensors are
                                provided as (batch, seq, feature). Default: False
                                (seq, batch, feature).
        """
        super(LayerNormLSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.batch_first = batch_first
        self.cell = LayerNormLSTMCell(input_size, hidden_size)

    def forward(self, x, initial_states=None):
        """
        Defines the forward pass of the LSTM layer.
        """
        # 1. Determine sequence length and batch size from input tensor
        if self.batch_first:
            # Input shape: (batch_size, seq_len, input_size)
            # We permute to (seq_len, batch_size, input_size) for easier iteration
            x = x.permute(1, 0, 2)

        seq_len, batch_size, _ = x.shape

        # 2. Initialize hidden and cell states if not provided
        if initial_states is None:
            h_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
            c_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
        else:
            h_t, c_t = initial_states

        # 3. Loop through the sequence and apply the cell
        outputs = []
        for t in range(seq_len):
            # Pass the input for the current time step and the current states
            h_t, c_t = self.cell(x[t], (h_t, c_t))
            outputs.append(h_t)

        # 4. Stack the outputs and format the final output tensor
        outputs = torch.stack(outputs, dim=0) # Shape: (seq_len, batch_size, hidden_size)

        if self.batch_first:
            # Permute back to (batch_size, seq_len, hidden_size)
            outputs = outputs.permute(1, 0, 2)

        return outputs, (h_t, c_t)

class MultilayerLayerNormLSTM(nn.Module):
    """
    A multi-layer LSTM made of LayerNormLSTMCell (same loop as MultilayerSpectralLSTM).
    """
    def __init__(self, input_size, hidden_size, num_layers=2, dropout=0.0, batch_first=False):
        """
        Initializes the MultilayerLayerNormLSTM layer.

        Args:
            input_size (int): The number of expected features in the input `x`.
            hidden_size (int): The number of features in the hidden state `h`.
            num_layers (int): Number of recurrent layers.
            dropout (float): If non-zero, introduces a Dropout layer on the outputs
                             of each LSTM layer except the last layer, with dropout
                             probability equal to `dropout`. Default: 0.0
            batch_first (bool): If True, then the input and output tensors are
                                provided as (batch, seq, feature). Default: False
                                (seq, batch, feature).
        """
        super(MultilayerLayerNormLSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first

        # Input size for the first layer is `input_size`, for others it's `hidden_size`
        self.cells = nn.ModuleList([LayerNormLSTMCell(input_size if i == 0 else hidden_size, hidden_size) for i in range(num_layers)])

        # Create dropout layer if needed
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    def forward(self, x, initial_states=None):
        """
        Defines the forward pass of the multi-layer LSTM.
        """
        # 1. Determine sequence length and batch size from input tensor
        if self.batch_first:
            # Input shape: (batch, seq, feature) -> (seq, batch, feature)
            x = x.permute(1, 0, 2)

        seq_len, batch_size, _ = x.shape

        # 2. Initialize hidden and cell states if not provided
        if initial_states is None:
            current_h = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
            current_c = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
        else:
            current_h, current_c = initial_states

        # 3. Loop through the sequence, and for each time step through the layers
        outputs = []
        for t in range(seq_len):
            layer_input = x[t]
            next_h_states = []
            next_c_states = []

            for layer_idx in range(self.num_layers):
                h_next, c_next = self.cells[layer_idx](layer_input, (current_h[layer_idx], current_c[layer_idx]))
                next_h_states.append(h_next)
                next_c_states.append(c_next)

                # The input for the next layer is the output of the current layer (with dropout, except after the last layer)
                layer_input = h_next
                if self.dropout is not None and layer_idx < self.num_layers - 1:
                    layer_input = self.dropout(layer_input)

            current_h = torch.stack(next_h_states)
            current_c = torch.stack(next_c_states)

            # The output for this time step is the hidden state from the last layer
            outputs.append(layer_input)

        # 4. Stack the outputs and format the final output tensor
        outputs = torch.stack(outputs, dim=0) # Shape: (seq_len, batch_size, hidden_size)

        if self.batch_first:
            # Permute back to (batch_size, seq_len, hidden_size)
            outputs = outputs.permute(1, 0, 2)

        return outputs, (current_h, current_c)
