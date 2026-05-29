import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dropout, Dense, LSTM
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
from vmdpy import VMD
import math
from data_utils import prepare_common_data_with_dates
from VPPSO import VPPSO
from PEO import PEO
import time

import warnings
warnings.filterwarnings('ignore')

SEED = 42
FONT_FAMILY = "Times New Roman"
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TIME_STEP = 7
VMD_ALPHA = 2000
VMD_TAU = 0.0
VMD_DC = 0
VMD_INIT = 1
VMD_TOL = 1e-7
PEO_K_MIN = 2
PEO_K_MAX = 10
PEO_THRESHOLD = 0.6
PEO_ORDER = 3
PEO_DELAY = 1
BASE_LSTM_UNITS = 100
BASE_DROPOUT_RATE = 0.2
BASE_LEARNING_RATE = 0.001
VPPSO_LB = [30, 0.1, 0.0001]
VPPSO_UB = [200, 0.5, 0.01]
VPPSO_DIM = len(VPPSO_LB)
VPPSO_NT = 50
VPPSO_MAX_ITER = 300
VPPSO_STEPS = [1, 0.01, 0.0001]
VPPSO_TRAIN_EPOCHS = 100
VPPSO_TRAIN_BATCH_SIZE = 14
FINAL_TRAIN_EPOCHS = 200
FINAL_TRAIN_BATCH_SIZE = 32
RESULTS_DIR_NAME = "results"
RESULTS_FILENAME = "VMD_VPPSO_LSTM_results.xlsx"

def set_seed(seed=42):
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    os.environ.setdefault("TF_CUDNN_DETERMINISTIC", "1")
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.keras.utils.set_random_seed(seed)
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

def nse(observed, simulated):
    observed = np.asarray(observed).reshape(-1)
    simulated = np.asarray(simulated).reshape(-1)
    denominator = np.sum((observed - np.mean(observed)) ** 2)
    if denominator == 0:
        return np.nan
    return 1 - np.sum((observed - simulated) ** 2) / denominator

def _print_metrics(label, actual, pred):
    actual = np.asarray(actual).reshape(-1)
    pred = np.asarray(pred).reshape(-1)
    if len(actual) == 0 or len(pred) == 0:
        print(f'{label}: empty after alignment; metrics skipped')
        return
    min_len = min(len(actual), len(pred))
    actual = actual[:min_len]
    pred = pred[:min_len]
    mse = mean_squared_error(actual, pred)
    mae = mean_absolute_error(actual, pred)
    nse_value = nse(actual, pred)
    rmse = math.sqrt(mse)
    print(f'{label}: MSE: {mse:.4f}, MAE: {mae:.4f}, NSE: {nse_value:.4f}, RMSE: {rmse:.4f}')

def vmd_vppso_lstm():
    set_seed(SEED)
    print('Running VMD-VPPSO-LSTM')
    plt.rcParams['font.sans-serif'] = [FONT_FAMILY]
    plt.rcParams['axes.unicode_minus'] = False

    data, dates, _, _, _, create_dataset = prepare_common_data_with_dates()
    train_ratio = TRAIN_RATIO
    val_ratio = VAL_RATIO
    time_step = TIME_STEP

    train_end = int(len(data) * train_ratio)
    val_end = int(len(data) * (train_ratio + val_ratio))
    train_raw = data[:train_end]
    val_raw = data[train_end:val_end]
    test_raw = data[val_end:]
    dates_train_raw = np.asarray(dates)[:train_end]
    dates_val_raw = np.asarray(dates)[train_end:val_end]
    dates_test_raw = np.asarray(dates)[val_end:]
    if min(len(train_raw), len(val_raw), len(test_raw)) <= time_step:
        raise ValueError(
            "Each split must contain more points than TIME_STEP. "
            f"Got train={len(train_raw)}, val={len(val_raw)}, "
            f"test={len(test_raw)}, TIME_STEP={time_step}."
        )

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_normalized = scaler.fit_transform(train_raw.reshape(-1, 1))
    val_normalized = scaler.transform(val_raw.reshape(-1, 1))
    test_normalized = scaler.transform(test_raw.reshape(-1, 1))
    X_train, Y_train = create_dataset(train_normalized, time_step)
    X_val, Y_val = create_dataset(val_normalized, time_step)
    X_test, Y_test = create_dataset(test_normalized, time_step)

    alpha = VMD_ALPHA
    tau = VMD_TAU
    DC = VMD_DC
    init = VMD_INIT
    tol = VMD_TOL

    print("Starting PEO K optimization on training set only...")
    K, peo_history = PEO(
        signal=train_raw,
        vmd_func=VMD,
        alpha=alpha,
        tau=tau,
        DC=DC,
        init=init,
        tol=tol,
        k_min=PEO_K_MIN,
        k_max=PEO_K_MAX,
        threshold=PEO_THRESHOLD,
        order=PEO_ORDER,
        delay=PEO_DELAY,
        verbose=True,
    )
    print(f"Selected VMD K by PEO: {K}")

    u_train, _, _ = VMD(train_raw, alpha, tau, K, DC, init, tol)
    u_val, _, _ = VMD(val_raw, alpha, tau, K, DC, init, tol)
    u_test, _, _ = VMD(test_raw, alpha, tau, K, DC, init, tol)

    modal_scalers = []
    train_datasets = []
    val_datasets = []
    test_datasets = []
    for i in range(K):
        scaler_modal = MinMaxScaler(feature_range=(0, 1))
        train_mode = u_train[i].reshape(-1, 1)
        val_mode = u_val[i].reshape(-1, 1)
        test_mode = u_test[i].reshape(-1, 1)

        if np.max(train_mode) - np.min(train_mode) == 0:
            train_mode_norm = np.zeros_like(train_mode)
            scaler_modal.fit(train_mode)
            val_mode_norm = np.zeros_like(val_mode)
            test_mode_norm = np.zeros_like(test_mode)
        else:
            train_mode_norm = scaler_modal.fit_transform(train_mode)
            val_mode_norm = scaler_modal.transform(val_mode)
            test_mode_norm = scaler_modal.transform(test_mode)

        modal_scalers.append(scaler_modal)
        train_datasets.append(create_dataset(train_mode_norm, time_step))
        val_datasets.append(create_dataset(val_mode_norm, time_step))
        test_datasets.append(create_dataset(test_mode_norm, time_step))

    def build_lstm_model(input_shape, units=BASE_LSTM_UNITS, dropout_rate=BASE_DROPOUT_RATE, learning_rate=BASE_LEARNING_RATE):
        model = Sequential()
        model.add(LSTM(units=units, return_sequences=True, input_shape=input_shape))
        model.add(Dropout(dropout_rate))
        model.add(LSTM(units=units))
        model.add(Dropout(dropout_rate))
        model.add(Dense(1))
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss='mse')
        return model

    def vppso_objective(params):
        units = int(params[0])
        dropout_rate = params[1]
        learning_rate = params[2]
        mse_list = []

        for i in range(K):
            X_train_modal, Y_train_modal = train_datasets[i]
            X_val_modal, Y_val_modal = val_datasets[i]
            if len(X_val_modal) == 0 or len(Y_val_modal) == 0:
                continue
            X_train_modal = X_train_modal.reshape(X_train_modal.shape[0], X_train_modal.shape[1], 1)
            model = build_lstm_model((time_step, 1), units, dropout_rate, learning_rate)
            model.fit(X_train_modal, Y_train_modal, epochs=VPPSO_TRAIN_EPOCHS, batch_size=VPPSO_TRAIN_BATCH_SIZE, verbose=0)
            X_val_modal = X_val_modal.reshape(X_val_modal.shape[0], X_val_modal.shape[1], 1)
            pred = model.predict(X_val_modal)
            mse = mean_squared_error(Y_val_modal, pred)
            mse_list.append(mse)

        return np.mean(mse_list) if mse_list else 1e9

    lb = VPPSO_LB
    ub = VPPSO_UB
    dim = VPPSO_DIM
    NT = VPPSO_NT
    max_iter = VPPSO_MAX_ITER

    print("Starting VPPSO parameter optimization...")
    start_time = time.time()

    gbest_fitness, gbest, _ = VPPSO(
        NT=NT,
        max_iteration=max_iter,
        lb=lb,
        ub=ub,
        dim=dim,
        fobj=vppso_objective,
        steps=VPPSO_STEPS
    )

    end_time = time.time()
    duration = end_time - start_time

    print(f"Best parameters: units={int(gbest[0])}, dropout_rate={gbest[1]}, learning_rate={gbest[2]}")
    print(f"VPPSO optimization time: {duration:.2f} s ({duration/60:.2f} min)")

    final_models = [None] * K
    for i in range(K):
        X_train_modal, Y_train_modal = train_datasets[i]
        X_val_modal, Y_val_modal = val_datasets[i]
        if len(X_train_modal) == 0:
            continue
        X_train_modal = X_train_modal.reshape(X_train_modal.shape[0], X_train_modal.shape[1], 1)
        if len(X_val_modal) > 0:
            X_val_modal = X_val_modal.reshape(X_val_modal.shape[0], X_val_modal.shape[1], 1)
        model = build_lstm_model((time_step, 1), int(gbest[0]), gbest[1], gbest[2])
        model.fit(
            X_train_modal,
            Y_train_modal,
            epochs=FINAL_TRAIN_EPOCHS,
            batch_size=FINAL_TRAIN_BATCH_SIZE,
            validation_data=(X_val_modal, Y_val_modal) if len(X_val_modal) > 0 else None,
            verbose=1
        )
        final_models[i] = model

    def predict_combined(models, datasets):
        combined_predictions = []
        for i, model in enumerate(models):
            if model is None:
                continue
            X_test_modal, _ = datasets[i]
            if len(X_test_modal) == 0:
                continue
            X_test_modal = X_test_modal.reshape(X_test_modal.shape[0], X_test_modal.shape[1], 1)
            pred = model.predict(X_test_modal)
            pred_rescaled = modal_scalers[i].inverse_transform(pred)
            combined_predictions.append(pred_rescaled)
        return np.sum(combined_predictions, axis=0) if combined_predictions else np.array([])

    train_predictions = predict_combined(final_models, train_datasets)
    val_predictions = predict_combined(final_models, val_datasets)
    test_predictions = predict_combined(final_models, test_datasets)
    actual_train = scaler.inverse_transform(Y_train.reshape(-1, 1))
    actual_val = scaler.inverse_transform(Y_val.reshape(-1, 1))
    actual_test = scaler.inverse_transform(Y_test.reshape(-1, 1))

    if test_predictions.size > 0:
        test_predictions = test_predictions[:len(actual_test)]

    if len(actual_test) == 0 or len(test_predictions) == 0:
        print("Error: Empty predictions or actual values.")
        return

    times_train = dates_train_raw[time_step:]
    times_val = dates_val_raw[time_step:]
    times_test = dates_test_raw[time_step:]

    def align_split(times, actual, pred):
        min_len = min(len(times), len(actual), len(pred))
        return times[:min_len], actual[:min_len], pred[:min_len]

    times_train, actual_train, train_predictions = align_split(times_train, actual_train, train_predictions)
    times_val, actual_val, val_predictions = align_split(times_val, actual_val, val_predictions)
    times_test, actual_test, test_predictions = align_split(times_test, actual_test, test_predictions)

    results_dir = os.path.join(os.path.dirname(__file__), RESULTS_DIR_NAME)
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, RESULTS_FILENAME)
    with pd.ExcelWriter(results_path) as writer:
        pd.DataFrame({"time": times_train, "actual": actual_train.flatten(), "predicted": train_predictions.flatten()}).to_excel(writer, sheet_name="train", index=False)
        pd.DataFrame({"time": times_val, "actual": actual_val.flatten(), "predicted": val_predictions.flatten()}).to_excel(writer, sheet_name="val", index=False)
        pd.DataFrame({"time": times_test, "actual": actual_test.flatten(), "predicted": test_predictions.flatten()}).to_excel(writer, sheet_name="test", index=False)
        pd.DataFrame({
            "K": [item["K"] for item in peo_history],
            "permutation_entropy": [
                ", ".join(f"{value:.6f}" for value in item["permutation_entropy"])
                for item in peo_history
            ],
        }).to_excel(writer, sheet_name="peo_k", index=False)
    print(f"Results saved to: {results_path}")

    _print_metrics('VMD-VPPSO-LSTM-Train', actual_train, train_predictions)
    _print_metrics('VMD-VPPSO-LSTM-Val', actual_val, val_predictions)
    _print_metrics('VMD-VPPSO-LSTM-Test', actual_test, test_predictions)
    print('VMD-VPPSO-LSTM finished')
    print(f"Best parameters: units={int(gbest[0])}, dropout_rate={gbest[1]}, learning_rate={gbest[2]}")
    print(f"VPPSO optimization time: {duration:.2f} s ({duration/60:.2f} min)")

    return actual_test, test_predictions

if __name__ == "__main__":
    actual_values, combined_predictions = vmd_vppso_lstm()
