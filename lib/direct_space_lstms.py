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
