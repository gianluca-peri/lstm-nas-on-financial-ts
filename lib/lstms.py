import torch
from torch import nn

class SimpleLSTMCell(nn.Module):
    """
    A simple implementation of a Long Short-Term Memory (LSTM) cell.

    This class defines the forward pass for a single LSTM cell, which can be
    used as a building block for a full LSTM layer. It does not use the
    built-in `nn.LSTM` or `nn.LSTMCell` from PyTorch, allowing for a
    clearer view of the underlying computations.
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
    
class SpectralLSTMCell(nn.Module):
    """
    A simple implementation of a Long Short-Term Memory (LSTM) cell.

    This class defines the forward pass for a single Spectral LSTM cell, which can be
    used as a building block for a full Spectral LSTM layer.
    """
    def __init__(self, input_size, hidden_size):
        """
        Initializes the SpectralLSTMCell.

        Args:
            input_size (int): The number of expected features in the input `x`.
            hidden_size (int): The number of features in the hidden state `h`.
        """
        super(SpectralLSTMCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.spectral_input_dim = input_size + hidden_size + 1 # +1 for bias neuron
        self.spectral_hidden_dim = hidden_size * 8
        self.spectral_output_dim = hidden_size * 4

        self.varphi1 = nn.Parameter(torch.empty(self.spectral_hidden_dim, self.spectral_input_dim), requires_grad=True)
        self.varphi2 = nn.Parameter(torch.empty(self.spectral_output_dim, self.spectral_hidden_dim), requires_grad=True)

        self.l2_diag = nn.Parameter(torch.empty(self.spectral_hidden_dim), requires_grad=True)
        self.l3_diag = nn.Parameter(torch.empty(self.spectral_output_dim), requires_grad=True)

        self.spectral_activation = nn.ReLU()

        # Init layernorm
        self.layer_norm = nn.LayerNorm(self.spectral_output_dim)

        nn.init.xavier_uniform_(self.varphi1)
        nn.init.xavier_uniform_(self.varphi2)

        with torch.no_grad():
            self.l2_diag.fill_(0.)
            self.l3_diag.fill_(1.)

    def forward(self, x, states):
        """
        Defines the forward pass of the LSTM cell.
        """
        h_prev, c_prev = states
        combined = torch.cat((x, h_prev), dim=1)

        # Bias neuron activation
        ones = torch.ones(combined.size(0), 1, device=x.device)
        combined = torch.cat([combined, ones], dim=1)
        # spectral weights via broadcasting
        W21 = -self.l2_diag.unsqueeze(1) * self.varphi1
        W32 = self.varphi2 * self.l2_diag.unsqueeze(0) - self.l3_diag.unsqueeze(1) * self.varphi2
        W31 = (self.l3_diag.unsqueeze(1) * self.varphi2 - self.varphi2 * self.l2_diag.unsqueeze(0)) @ self.varphi1
        # apply spectral pass
        middle_activations = self.spectral_activation(torch.matmul(W21, combined.t()))
        output = torch.matmul(W31, combined.t()) + torch.matmul(W32, middle_activations)
        all_gates = self.layer_norm(output.t())

        i, f, g, o = torch.chunk(all_gates, 4, dim=1)

        i_t = torch.sigmoid(i)
        f_t = torch.sigmoid(f)
        g_t = torch.tanh(g)
        o_t = torch.sigmoid(o)

        c_next = (f_t * c_prev) + (i_t * g_t)
        h_next = o_t * torch.tanh(c_next)

        return h_next, c_next
    
class SpectralLSTM(nn.Module):
    """
    A simple implementation of a Spectral Long Short-Term Memory (LSTM) layer.
    """
    def __init__(self, input_size, hidden_size, batch_first=False):
        """
        Initializes the SpectralLSTM layer.

        Args:
            input_size (int): The number of expected features in the input `x`.
            hidden_size (int): The number of features in the hidden state `h`.
            batch_first (bool): If True, then the input and output tensors are
                                provided as (batch, seq, feature). Default: False
                                (seq, batch, feature).
        """
        super(SpectralLSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.batch_first = batch_first
        self.cell = SpectralLSTMCell(input_size, hidden_size)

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

class MultilayerSpectralLSTM(nn.Module):
    """
    A simple implementation of a multi-layer Spectral LSTM.
    """
    def __init__(self, input_size, hidden_size, num_layers=2, dropout=0.0, batch_first=False):
        """
        Initializes the MultilayerSpectralLSTM layer.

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
        super(MultilayerSpectralLSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_prob = dropout
        self.batch_first = batch_first

        self.cells = nn.ModuleList()
        # Create the LSTM cells for each layer
        for i in range(num_layers):
            # Input size for the first layer is `input_size`, for others it's `hidden_size`
            layer_input_size = input_size if i == 0 else hidden_size
            self.cells.append(SpectralLSTMCell(layer_input_size, hidden_size))

        # Create dropout layer if needed
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    def forward(self, x, initial_states=None):
        """
        Defines the forward pass of the multi-layer Spectral LSTM.

        Args:
            x (torch.Tensor): The input sequence.
            initial_states (tuple, optional): A tuple (h_0, c_0) of initial
                hidden and cell states. h_0 and c_0 should have shape
                (num_layers, batch_size, hidden_size). Defaults to zeros.

        Returns:
            A tuple (output, (h_n, c_n)):
                - output: The output features (h_t) from the last layer for each
                          time step.
                - h_n: The final hidden state for each element in the batch.
                - c_n: The final cell state for each element in the batch.
        """
        # 1. Determine sequence length and batch size from input tensor
        if self.batch_first:
            # Input shape: (batch, seq, feature) -> (seq, batch, feature)
            x = x.permute(1, 0, 2)

        seq_len, batch_size, _ = x.shape

        # 2. Initialize hidden and cell states if not provided
        if initial_states is None:
            h_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
            c_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
        else:
            h_0, c_0 = initial_states

        # List to store the outputs of the last layer for each time step
        outputs = []
        # Tensors to store the final states of each layer
        h_n = []
        c_n = []

        # 3. Loop through the sequence
        for t in range(seq_len):
            layer_input = x[t]
            next_h_states = []
            next_c_states = []

            # Loop through each layer
            for layer_idx in range(self.num_layers):
                h_t = h_0[layer_idx]
                c_t = c_0[layer_idx]

                # Pass input through the current layer's cell
                h_next, c_next = self.cells[layer_idx](layer_input, (h_t, c_t))

                # Store the new states
                next_h_states.append(h_next)
                next_c_states.append(c_next)

                # The input for the next layer is the output of the current layer
                layer_input = h_next

                # Apply dropout if it's not the last layer
                if self.dropout is not None and layer_idx < self.num_layers - 1:
                    layer_input = self.dropout(layer_input)

            # Update the hidden and cell states for the next time step
            h_0 = torch.stack(next_h_states)
            c_0 = torch.stack(next_c_states)

            # The output for this time step is the hidden state from the last layer
            outputs.append(layer_input)

        # 4. Stack the outputs and format the final output tensor
        # Shape: (seq_len, batch_size, hidden_size)
        outputs = torch.stack(outputs, dim=0)

        if self.batch_first:
            # Permute back to (batch_size, seq_len, hidden_size)
            outputs = outputs.permute(1, 0, 2)

        # The final hidden and cell states are the last computed states
        h_n = h_0
        c_n = c_0

        return outputs, (h_n, c_n)
    
class HeavySpectralLSTMCell(nn.Module):
    """
    A heavy implementation of a Spectral Long Short-Term Memory (LSTM) cell.
    """
    def __init__(self, input_size, hidden_size):
        """
        Initializes the HeavySpectralLSTMCell.

        Args:
            input_size (int): The number of expected features in the input `x`.
            hidden_size (int): The number of features in the hidden state `h`.
        """
        super(HeavySpectralLSTMCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.spectral_input_dim = input_size + hidden_size + 1 # +1 for bias neuron
        self.spectral_hidden_dim_1 = hidden_size * 8
        self.spectral_hidden_dim_2 = hidden_size * 8
        self.spectral_output_dim = hidden_size * 4

        self.varphi1 = nn.Parameter(torch.empty(self.spectral_hidden_dim_1, self.spectral_input_dim), requires_grad=True)
        self.varphi2 = nn.Parameter(torch.empty(self.spectral_hidden_dim_2, self.spectral_hidden_dim_1), requires_grad=True)
        self.varphi3 = nn.Parameter(torch.empty(self.spectral_output_dim, self.spectral_hidden_dim_2), requires_grad=True)

        self.l2_diag = nn.Parameter(torch.empty(self.spectral_hidden_dim_1), requires_grad=True)
        self.l3_diag = nn.Parameter(torch.empty(self.spectral_hidden_dim_2), requires_grad=True)
        self.l4_diag = nn.Parameter(torch.empty(self.spectral_output_dim), requires_grad=True)

        self.spectral_activation = nn.ReLU()

        # Init layernorm
        self.layernorm1 = nn.LayerNorm(self.spectral_hidden_dim_2)
        self.layernorm2 = nn.LayerNorm(self.spectral_output_dim)

        nn.init.xavier_uniform_(self.varphi1)
        nn.init.xavier_uniform_(self.varphi2)
        nn.init.xavier_uniform_(self.varphi3)

        with torch.no_grad():
            self.l2_diag.fill_(0.)
            self.l3_diag.fill_(0.)
            self.l4_diag.fill_(1.)


    def forward(self, x, states):
        """
        Defines the forward pass of the LSTM cell.
        """
        h_prev, c_prev = states
        combined = torch.cat((x, h_prev), dim=1)

        # Bias neuron activation
        ones = torch.ones(combined.size(0), 1, device=x.device)
        combined = torch.cat([combined, ones], dim=1)
        # spectral weights via broadcasting
        W21 = -self.l2_diag.unsqueeze(1) * self.varphi1
        W32 = self.varphi2 * self.l2_diag.unsqueeze(0) - self.l3_diag.unsqueeze(1) * self.varphi2
        W43 = self.varphi3 * self.l3_diag.unsqueeze(0) - self.l4_diag.unsqueeze(1) * self.varphi3
        W31 = (self.l3_diag.unsqueeze(1) * self.varphi2 - self.varphi2 * self.l2_diag.unsqueeze(0)) @ self.varphi1
        W42 = (self.l4_diag.unsqueeze(1) * self.varphi3 - self.varphi3 * self.l3_diag.unsqueeze(0)) @ self.varphi2
        W41 = (self.varphi3 * self.l3_diag.unsqueeze(0) - self.l4_diag.unsqueeze(1) * self.varphi3) @ self.varphi2 @ self.varphi1
        # apply spectral pass
        layer2_activations = self.spectral_activation(torch.matmul(W21, combined.t()))
        layer3_activations = self.spectral_activation(torch.matmul(W31, combined.t()) + torch.matmul(W32, layer2_activations))
        layer3_activations = self.layernorm1(layer3_activations.t()).t()
        output = torch.matmul(W41, combined.t()) + torch.matmul(W42, layer2_activations) + torch.matmul(W43, layer3_activations)
        all_gates = self.layernorm2(output.t())

        i, f, g, o = torch.chunk(all_gates, 4, dim=1)

        i_t = torch.sigmoid(i)
        f_t = torch.sigmoid(f)
        g_t = torch.tanh(g)
        o_t = torch.sigmoid(o)

        c_next = (f_t * c_prev) + (i_t * g_t)
        h_next = o_t * torch.tanh(c_next)

        return h_next, c_next
    
class HeavySpectralLSTM(nn.Module):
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
        super(HeavySpectralLSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.batch_first = batch_first
        self.cell = HeavySpectralLSTMCell(input_size, hidden_size)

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
    
class MultilayerHeavySpectralLSTM(nn.Module):
    """
    A simple implementation of a multi-layer Heavy Spectral LSTM.
    """
    def __init__(self, input_size, hidden_size, num_layers=2, dropout=0.1, batch_first=False):
        """
        Initializes the MultilayerHeavySpectralLSTM layer.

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
        super(MultilayerHeavySpectralLSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_prob = dropout
        self.batch_first = batch_first

        self.cells = nn.ModuleList()
        # Create the LSTM cells for each layer
        for i in range(num_layers):
            # Input size for the first layer is `input_size`, for others it's `hidden_size`
            layer_input_size = input_size if i == 0 else hidden_size
            self.cells.append(HeavySpectralLSTMCell(layer_input_size, hidden_size))

        # Create dropout layer if needed
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    def forward(self, x, initial_states=None):
        """
        Defines the forward pass of the multi-layer Heavy Spectral LSTM.

        Args:
            x (torch.Tensor): The input sequence.
            initial_states (tuple, optional): A tuple (h_0, c_0) of initial
                hidden and cell states. h_0 and c_0 should have shape
                (num_layers, batch_size, hidden_size). Defaults to zeros.
        """
        # 1. Determine sequence length and batch size from input tensor
        if self.batch_first:
            x = x.permute(1, 0, 2)

        seq_len, batch_size, _ = x.shape

        # 2. Initialize hidden and cell states if not provided
        if initial_states is None:
            h_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
            c_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
        else:
            h_0, c_0 = initial_states

        outputs = []

        # 3. Loop through the sequence
        for t in range(seq_len):
            layer_input = x[t]
            next_h_states = []
            next_c_states = []

            # Loop through each layer
            for layer_idx, cell in enumerate(self.cells):
                h_t = h_0[layer_idx]
                c_t = c_0[layer_idx]

                h_next, c_next = cell(layer_input, (h_t, c_t))

                next_h_states.append(h_next)
                next_c_states.append(c_next)

                layer_input = h_next

                if self.dropout is not None and layer_idx < self.num_layers - 1:
                    layer_input = self.dropout(layer_input)

            # Update hidden and cell states for next time step
            h_0 = torch.stack(next_h_states)
            c_0 = torch.stack(next_c_states)

            outputs.append(layer_input)

        outputs = torch.stack(outputs, dim=0)

        if self.batch_first:
            outputs = outputs.permute(1, 0, 2)

        return outputs, (h_0, c_0)
