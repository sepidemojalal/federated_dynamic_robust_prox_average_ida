
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from shared import AccelTimeSeriesDataset, LSTMModel, set_seed


NUM_VEHICLES = 30
SEQUENCE_LENGTH = 10
HORIZON_STEPS = 25
BATCH_SIZE = 32
N_TRIALS = 50
SUBSET_SIZE = 20
SEED = 42
MODEL_PATH = "models/fedavg_global_a1_only.pt"


def subsample_mse_no_replacement(y_true, y_pred, sample_size=20, n_trials=50, seed=42):
    """Draw multiple MSE estimates on random 20-of-68 subsets (no replacement).

    This implements the bootstrap-like resampling used for ANOVA:
      - A test series of length 102 becomes 68 prediction windows.
      - Each trial picks 20 distinct indices out of those 68.
      - MSE is computed on that subset.
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    n = len(y_true)
    assert sample_size <= n, "sample_size must be <= number of samples"

    rng = np.random.default_rng(seed)
    mse_trials = []

    for _ in range(n_trials):
        idx = rng.choice(n, size=sample_size, replace=False)
        mse = np.mean((y_pred[idx] - y_true[idx]) ** 2)
        mse_trials.append(mse)

    return np.array(mse_trials)


def evaluate_vehicle(global_model, test_df, device, vehicle_id):
    """Run the trained global model on a single vehicle's test series.

    - test_df: 102-point time series which must include column 'a1'
    - Using only a1, AccelTimeSeriesDataset(102) -> 68 windows of length 10.
    - Returns (y_true, y_pred, mse_full).
    """
    test_dataset = AccelTimeSeriesDataset(
        test_df,
        sequence_length=SEQUENCE_LENGTH,
        horizon_steps=HORIZON_STEPS,
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"[Vehicle {vehicle_id}] Number of test windows: {len(test_dataset)} (expected 68)")

    global_model.eval()
    all_y_true, all_y_pred = [], []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            y_pred = global_model(X_batch)

            all_y_true.append(y_batch.cpu().numpy())
            all_y_pred.append(y_pred.cpu().numpy())

    y_true = np.concatenate(all_y_true, axis=0).reshape(-1)
    y_pred = np.concatenate(all_y_pred, axis=0).reshape(-1)

    mse_full = float(np.mean((y_pred - y_true) ** 2))
    return y_true, y_pred, mse_full


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Trained model not found at: {MODEL_PATH}")

    # Load the trained global LSTM
    global_model = LSTMModel(
        input_size=1,
        hidden_size=64,
        num_layers=2,
        prediction_length=1,
    ).to(device)
    state_dict = torch.load(MODEL_PATH, map_location=device)
    global_model.load_state_dict(state_dict)
    print(f"Loaded trained global model from: {MODEL_PATH}")

    os.makedirs("eval_outputs", exist_ok=True)

    per_vehicle_summary = []

    for vid in range(1, NUM_VEHICLES + 1):
        test_path = f"data/X_Test_V_id_{vid}.csv"
        if not os.path.exists(test_path):
            raise FileNotFoundError(f"Test file not found: {test_path}")

        test_df = pd.read_csv(test_path)
        if "a1" not in test_df.columns:
            raise ValueError(f"Test file {test_path} must contain an 'a1' column")

        # 102 -> 68 windows -> predictions at 2.5 s horizon
        y_true, y_pred, mse_full = evaluate_vehicle(global_model, test_df, device, vid)

        # Save 68 predicted accelerations for this vehicle
        preds_df = pd.DataFrame({
            "vehicle_id": vid,
            "sample_idx": np.arange(len(y_true)),
            "y_true": y_true,
            "y_pred": y_pred,
        })
        preds_path = f"eval_outputs/predictions_test_vehicle_{vid}.csv"
        preds_df.to_csv(preds_path, index=False)
        print(f"[Vehicle {vid}] Saved predictions to {preds_path}")

        # Resampling: 50 trials, each 20-out-of-68, without replacement
        mse_trials = subsample_mse_no_replacement(
            y_true=y_true,
            y_pred=y_pred,
            sample_size=SUBSET_SIZE,
            n_trials=N_TRIALS,
            seed=SEED,
        )

        trials_path = f"eval_outputs/mse_trials_vehicle_{vid}.csv"
        pd.DataFrame({"MSE": mse_trials}).to_csv(trials_path, index=False)
        print(f"[Vehicle {vid}] Saved {N_TRIALS} trial MSEs to {trials_path}")

        mse_mean = float(mse_trials.mean())
        ci_low, ci_high = np.percentile(mse_trials, [2.5, 97.5])

        per_vehicle_summary.append({
            "vehicle_id": vid,
            "mse_full": mse_full,
            "mse_trials_mean": mse_mean,
            "mse_trials_ci_low": float(ci_low),
            "mse_trials_ci_high": float(ci_high),
        })

    summary_df = pd.DataFrame(per_vehicle_summary)
    summary_path = "eval_outputs/per_vehicle_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved per-vehicle summary to: {summary_path}")
    print("Evaluation completed successfully. You can now use the 50-trial MSEs for ANOVA.")


if __name__ == "__main__":
    main()
