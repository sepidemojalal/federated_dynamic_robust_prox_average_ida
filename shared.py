
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AccelTimeSeriesDataset(Dataset):
    """Univariate time-series dataset using only a1.

    For a series of length N:

      - Input X:  sequence_length history of a1 -> shape (sequence_length, 1)
      - Target y: a1 at horizon_steps after the LAST input step -> scalar

    With N=248, sequence_length=10, horizon_steps=25:
      => 214 samples.

    With N=102, same settings:
      => 68 samples.
    """

    def __init__(self, df, sequence_length: int = 10, horizon_steps: int = 25):
        self.sequence_length = sequence_length
        self.horizon_steps = horizon_steps

        # Use only a1 column (ignore v1, delta_x, delta_v, idx, id, etc.)
        if "a1" not in df.columns:
            raise ValueError("Input DataFrame must contain an 'a1' column")
        df = df[["a1"]].reset_index(drop=True)
        data = df.values  # shape (N, 1)

        X, y = [], []
        n = len(data)

        # target_idx = i + sequence_length - 1 + horizon_steps <= n - 1
        max_start = n - sequence_length - horizon_steps + 1

        if max_start <= 0:
            raise ValueError(
                f"Not enough time steps: got N={n}, need at least "
                f"{sequence_length + horizon_steps} to build one sample"
            )

        for i in range(max_start):
            # 10-step history (sequence_length, 1)
            X.append(data[i : i + sequence_length, :])

            last_input_idx = i + sequence_length - 1
            target_idx = last_input_idx + horizon_steps

            # future acceleration a1 (scalar)
            y.append(data[target_idx, 0])

        self.X = torch.tensor(np.array(X), dtype=torch.float32)
        self.y = torch.tensor(np.array(y).reshape(-1, 1), dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LSTMModel(nn.Module):
    """Univariate LSTM: input = a1 history, output = a1 2.5 s ahead."""

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        prediction_length: int = 1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, prediction_length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)

        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]   # last time step
        out = self.fc(out)    # (batch_size, prediction_length)
        return out
