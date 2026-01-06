
import os
import pandas as pd
import flwr as fl
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from shared import AccelTimeSeriesDataset, LSTMModel, set_seed


NUM_VEHICLES = 30
SEQUENCE_LENGTH = 10
HORIZON_STEPS = 25
BATCH_SIZE = 32
NUM_ROUNDS = 20
SEED = 42


class VehicleClient(fl.client.NumPyClient):
    """Federated client representing a single vehicle."""

    def __init__(self, vehicle_id: int, train_df: pd.DataFrame, device: torch.device):
        self.vehicle_id = vehicle_id
        self.device = device

        # 248 raw points -> 214 windows (for default seq_len=10, horizon=25)
        self.train_dataset = AccelTimeSeriesDataset(
            train_df,
            sequence_length=SEQUENCE_LENGTH,
            horizon_steps=HORIZON_STEPS,
        )
        self.train_loader = DataLoader(self.train_dataset, batch_size=BATCH_SIZE, shuffle=True)

        # Print the 214 future accelerations for this vehicle (sanity check)
        targets = self.train_dataset.y.squeeze().numpy()
        print(f"\n[Vehicle {vehicle_id}] Number of training windows: {len(self.train_dataset)} (expected 214)")
        print(f"[Vehicle {vehicle_id}] Training target accelerations (a1 at 2.5 s horizon):")
        print(targets)

        # Shared LSTM architecture across all vehicles
        self.model = LSTMModel(
            input_size=1,      # only a1
            hidden_size=64,
            num_layers=2,
            prediction_length=1,
        ).to(self.device)

        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)

    # ----- Flower client API -----

    def get_parameters(self, config):
        return [p.detach().cpu().numpy() for p in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        state_dict = {}
        for (k, _), v in zip(self.model.state_dict().items(), parameters):
            state_dict[k] = torch.tensor(v, dtype=torch.float32, device=self.device)
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        # Receive global weights from server and train on ALL windows for this vehicle
        self.set_parameters(parameters)
        self.model.train()

        for _ in range(1):  # local epochs per round (tune if desired)
            for X_batch, y_batch in self.train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                self.optimizer.zero_grad()
                y_pred = self.model(X_batch)
                loss = self.criterion(y_pred, y_batch)
                loss.backward()
                self.optimizer.step()

        return self.get_parameters(config), len(self.train_dataset), {}

    def evaluate(self, parameters, config):
        # Optional: evaluation on local training data
        self.set_parameters(parameters)
        self.model.eval()
        loss_sum, n = 0.0, 0

        with torch.no_grad():
            for X_batch, y_batch in self.train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                y_pred = self.model(X_batch)
                loss = self.criterion(y_pred, y_batch)
                loss_sum += loss.item() * X_batch.size(0)
                n += X_batch.size(0)

        mse = loss_sum / n if n > 0 else float("nan")
        return float(mse), n, {"mse": float(mse)}


def get_update_fn(global_model: LSTMModel, device: torch.device):
    """Update the global_model weights on the server each round.

    We don't do true server-side evaluation here, just keep the global model
    synchronized with the aggregated parameters so we can save it at the end.
    """

    def evaluate(server_round, parameters, config):
        state_dict = {}
        for (k, _), v in zip(global_model.state_dict().items(), parameters):
            state_dict[k] = torch.tensor(v, dtype=torch.float32, device=device)
        global_model.load_state_dict(state_dict, strict=True)
        # Return dummy loss/metrics
        return 0.0, {"dummy": 0.0}

    return evaluate


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---- Load each vehicle's training data into a dict ----
    train_dfs = {}
    for vid in range(1, NUM_VEHICLES + 1):
        path = f"data/X_Train_V_id_{vid}.csv"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Training file not found: {path}")
        df = pd.read_csv(path)
        train_dfs[vid] = df

    # ---- Global model on the server ----
    global_model = LSTMModel(
        input_size=1,
        hidden_size=64,
        num_layers=2,
        prediction_length=1,
    ).to(device)

    # ---- client_fn: map Flower cid -> vehicle_id -> that vehicle's DataFrame ----
    def client_fn(cid: str):
        """Create a VehicleClient for the given Flower client id.

        Flower uses string IDs: "0", "1", ..., "29".
        We map:

            cid = "0" -> vehicle_id = 1 -> train_dfs[1]
            cid = "1" -> vehicle_id = 2 -> train_dfs[2]
            ...
            cid = "29" -> vehicle_id = 30 -> train_dfs[30]
        """
        vehicle_id = int(cid) + 1
        train_df = train_dfs[vehicle_id]
        return VehicleClient(vehicle_id, train_df, device)

    strategy = fl.server.strategy.FedAvg(
        evaluate_fn=get_update_fn(global_model, device)
    )

    # ---- Run FL simulation: server + 30 clients in a single process ----
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_VEHICLES,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    # ---- Save final global model ----
    os.makedirs("models", exist_ok=True)
    model_path = "models/fedavg_global_a1_only.pt"
    torch.save(global_model.state_dict(), model_path)
    print(f"\nSaved trained global model to: {model_path}")
    print("Training completed successfully. You can now run eval_fl.py for testing and ANOVA.")    


if __name__ == "__main__":
    main()
