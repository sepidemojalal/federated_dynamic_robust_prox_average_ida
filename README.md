# Federated LSTM for 2.5 s Ahead Acceleration Prediction (a1 Only)

This repository contains a Flower-based federated learning setup for predicting
vehicle acceleration 2.5 seconds into the future using only the follower
vehicle's acceleration history (`a1`).

Each **vehicle** is treated as an FL client. For each vehicle `v`:

- A **training file** `data/X_Train_V_id_v.csv` with 248 time steps.
- A **test file** `data/X_Test_V_id_v.csv` with 102 time steps.

Both files must contain an `a1` column (other columns such as `v1`, `delta_x`,
`delta_v`, `idx`, `id` are ignored in this univariate setup).

## Modeling setup

- Sampling period: **0.1 s** per time step.
- History window: **10 steps** (1 second of `a1` history).
- Prediction horizon: **25 steps** ahead (2.5 seconds after the **last input step**).

For a series of length `N`:

- Number of training samples:
  `N - sequence_length - horizon_steps + 1`.

So:

- Training series length `N = 248` → `248 - 10 - 25 + 1 = 214` windows.
- Test series length `N = 102`   → `102 - 10 - 25 + 1 = 68` windows.

Each sample consists of:

- Input `X`: shape `(10, 1)` → 10-step history of `a1`.
- Target `y`: shape `(1,)`   → `a1` at 2.5 s horizon.

## Files

- `shared.py`
  - `set_seed(seed)`: reproducibility helper.
  - `AccelTimeSeriesDataset`: builds (X, y) windows using only `a1`.
  - `LSTMModel`: univariate LSTM that maps `(batch, 10, 1)` → `(batch, 1)`.

- `train_fl.py`
  - Federated training script using **Flower simulation mode** and **FedAvg**.
  - Assumes 30 vehicles (`NUM_VEHICLES = 30`), each with a training file:
    `data/X_Train_V_id_1.csv`, ..., `data/X_Train_V_id_30.csv`.
  - Each vehicle is represented by a `VehicleClient` using **only its own**
    248-point series (no mixing of data between vehicles).
  - For each vehicle, prints:
    - The number of training windows (expected 214).
    - The 214 target accelerations (a1 at 2.5 s horizon).
  - After `NUM_ROUNDS` FL rounds, saves the final global model to:
    - `models/fedavg_global_a1_only.pt`.

- `eval_fl.py`
  - Evaluation script that loads the trained global model and runs it on the
    per-vehicle test data.
  - Expects 30 test files:
    `data/X_Test_V_id_1.csv`, ..., `data/X_Test_V_id_30.csv`, each of length 102.
  - For each vehicle:
    - Builds 68 windows using only `a1` (10-step history, 2.5 s horizon).
    - Obtains 68 predictions from the global model.
    - Computes **full-test MSE** over all 68 pairs.
    - Performs **50 resampling trials**:
      - In each trial, randomly select 20 distinct indices out of 68 (without replacement).
      - Compute MSE on that 20-sample subset.
    - Saves:
      - `eval_outputs/predictions_test_vehicle_v.csv`:
        - columns: `vehicle_id`, `sample_idx`, `y_true`, `y_pred`.
      - `eval_outputs/mse_trials_vehicle_v.csv`:
        - column: `MSE`, one row per trial (50 rows).
  - Also creates:
    - `eval_outputs/per_vehicle_summary.csv` summarizing, for each vehicle:
      - `mse_full` (full-test MSE on 68 samples),
      - `mse_trials_mean`,
      - `mse_trials_ci_low` (2.5th percentile),
      - `mse_trials_ci_high` (97.5th percentile).

These 50 MSE values per vehicle can be used for constructing confidence
intervals and for subsequent ANOVA analysis comparing multiple FL algorithms.

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Running training

1. Place your train CSV files under `data/`:

   - `data/X_Train_V_id_1.csv`
   - `data/X_Train_V_id_2.csv`
   - ...
   - `data/X_Train_V_id_30.csv`

   Each file must:
   - have length 248,
   - contain at least the column `a1` (other columns are ignored).

2. Run federated training:

```bash
python train_fl.py
```

This will:

- Start a Flower **simulation** with 30 virtual clients (one per vehicle).
- Train a shared univariate LSTM model with FedAvg.
- Print the 214 target accelerations per vehicle.
- Save the final global model to `models/fedavg_global_a1_only.pt`.

## Running evaluation and ANOVA-preparation

1. Place your test CSV files under `data/`:

   - `data/X_Test_V_id_1.csv`
   - `data/X_Test_V_id_2.csv`
   - ...
   - `data/X_Test_V_id_30.csv`

   Each file must:
   - have length 102,
   - contain at least the column `a1`.

2. Run evaluation:

```bash
python eval_fl.py
```

This will:

- Load `models/fedavg_global_a1_only.pt`.
- For each vehicle, generate 68 predictions of `a1` at 2.5 s horizon.
- Compute full-test MSE per vehicle.
- Run 50 trials of 20-out-of-68 MSE computation (without replacement).
- Save:
  - `eval_outputs/predictions_test_vehicle_v.csv`,
  - `eval_outputs/mse_trials_vehicle_v.csv`,
  - `eval_outputs/per_vehicle_summary.csv`.

You can then use the saved 50-trial MSE values as input to your ANOVA
pipeline (for example, comparing FedAvg, FedProx, FedDyn, FedRobust, FedIDA).

## Extending to other FL algorithms

To evaluate other FL strategies:

- You can copy `train_fl.py` to e.g. `train_fedprox.py` and replace the
  `strategy = fl.server.strategy.FedAvg(...)` line with the appropriate
  Flower strategy implementation (or a custom one).
- As long as the model architecture and dataset are the same, you can reuse
  `eval_fl.py` to generate predictions and trial MSEs for each algorithm and
  then compare them using ANOVA.
