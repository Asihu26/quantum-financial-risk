import time
import numpy as np
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def metric_row(y, pred, model, train_s, predict_s):
    return {
        "Model": model,
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": float(r2_score(y, pred)) if len(y) > 1 else float("nan"),
        "Train_seconds": float(train_s),
        "Predict_seconds": float(predict_s),
    }

def fit_classical(X_train, y_train, X_test):
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=250, max_depth=8, min_samples_leaf=3,
            random_state=42, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=180, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
            random_state=42
        )
    }
    predictions, metrics = {}, []
    for name, estimator in models.items():
        t0 = time.perf_counter()
        estimator.fit(X_train, y_train)
        train_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = estimator.predict(X_test)
        predict_s = time.perf_counter() - t0
        predictions[name] = pred
        metrics.append(metric_row(y_test_placeholder(y_train, y_test_len=len(pred)), pred, name, train_s, predict_s))
    return predictions, metrics

def y_test_placeholder(y_train, y_test_len):
    # Internal placeholder; replaced by score_models in app with the real y_test.
    return np.zeros(y_test_len)

def score_models(y_test, predictions, timing):
    rows = []
    for name, pred in predictions.items():
        tr, pr = timing.get(name, (np.nan, np.nan))
        rows.append(metric_row(y_test, pred, name, tr, pr))
    return rows

def fit_quantum_vqr(X_train, y_train, X_test, epochs=25, max_train=160, n_qubits=4, seed=42):
    """Four-qubit PennyLane variational quantum regressor (simulator experiment)."""
    import pennylane as qml
    from pennylane import numpy as pnp
    rng = np.random.default_rng(seed)
    if X_train.shape[1] != n_qubits:
        raise ValueError("Feature count must equal the configured qubit count.")
    if len(X_train) > max_train:
        idx = np.linspace(0, len(X_train)-1, max_train, dtype=int)
        Xtr, ytr = X_train[idx], y_train[idx]
    else:
        Xtr, ytr = X_train, y_train
    xs, ys = StandardScaler(), StandardScaler()
    Xtr_s = xs.fit_transform(Xtr)
    Xte_s = xs.transform(X_test)
    ytr_s = ys.fit_transform(np.asarray(ytr).reshape(-1,1)).ravel()
    # AngleEmbedding expects angles in a bounded range.
    Xtr_s = np.tanh(Xtr_s) * np.pi
    Xte_s = np.tanh(Xte_s) * np.pi
    dev = qml.device("default.qubit", wires=n_qubits)
    layers = 2
    @qml.qnode(dev, interface="autograd")
    def circuit(x, weights):
        qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
    def predict_one(x, weights, readout, bias):
        return pnp.dot(readout, pnp.stack(circuit(x, weights))) + bias
    def loss(weights, readout, bias):
        preds = pnp.stack([predict_one(x, weights, readout, bias) for x in Xtr_s])
        return pnp.mean((preds - ytr_s)**2)
    shape = qml.StronglyEntanglingLayers.shape(n_layers=layers, n_wires=n_qubits)
    weights = pnp.array(rng.normal(0, .08, shape), requires_grad=True)
    readout = pnp.array(rng.normal(0, .1, n_qubits), requires_grad=True)
    bias = pnp.array(0.0, requires_grad=True)
    opt = qml.AdamOptimizer(stepsize=.025)
    t0 = time.perf_counter()
    for _ in range(int(epochs)):
        weights, readout, bias = opt.step(loss, weights, readout, bias)
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred_scaled = np.array([float(predict_one(pnp.array(x), weights, readout, bias)) for x in Xte_s])
    predict_s = time.perf_counter() - t0
    pred = ys.inverse_transform(pred_scaled.reshape(-1,1)).ravel()
    return pred, train_s, predict_s, {"qubits": n_qubits, "layers": layers, "epochs": int(epochs), "quantum_train_samples": len(Xtr)}

def run_experiment(model_df, feature_cols, epochs=25, max_quantum_samples=160):
    from sklearn.preprocessing import StandardScaler
    n = len(model_df)
    if n < 120:
        raise ValueError("At least 120 daily observations are recommended for a chronological experiment.")
    i_train, i_val = int(n*.70), int(n*.85)
    # Fixed hyperparameters: fit on the first 70%; reserve 15% validation
    # observations, and report final metrics only on the last 15% test block.
    X = model_df[feature_cols].to_numpy(float)
    y = model_df["Target_RV5"].to_numpy(float)
    dates = model_df["Date"].to_numpy()
    X_train, X_test = X[:i_train], X[i_val:]
    y_train, y_test = y[:i_train], y[i_val:]
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    classical = {
        "Random Forest": RandomForestRegressor(n_estimators=250, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=180, learning_rate=.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=42)
    }
    preds, timing = {}, {}
    for name, model in classical.items():
        t0=time.perf_counter(); model.fit(X_train_s, y_train); tr=time.perf_counter()-t0
        t0=time.perf_counter(); p=model.predict(X_test_s); pr=time.perf_counter()-t0
        preds[name]=p; timing[name]=(tr,pr)
    qpred, qtr, qpr, qmeta = fit_quantum_vqr(X_train_s, y_train, X_test_s, epochs=epochs, max_train=max_quantum_samples)
    preds["Quantum VQR (PennyLane)"] = qpred
    timing["Quantum VQR (PennyLane)"] = (qtr,qpr)
    metrics = score_models(y_test, preds, timing)
    out = model_df.iloc[i_val:][["Date","Target_RV5"]].copy().rename(columns={"Target_RV5":"Actual"})
    for name, p in preds.items():
        out[name] = p
    return {
        "predictions": out, "metrics": metrics, "qmeta": qmeta,
        "train_end": str(pd_date(dates[i_train-1])),
        "validation_start": str(pd_date(dates[i_train])),
        "validation_end": str(pd_date(dates[i_val-1])),
        "test_start": str(pd_date(dates[i_val])),
        "test_end": str(pd_date(dates[-1])),
        "feature_cols": feature_cols,
        "n_total": n, "n_train": i_train, "n_validation": i_val-i_train, "n_test": len(y_test),
    }

def pd_date(x):
    import pandas as pd
    return pd.Timestamp(x).date()
