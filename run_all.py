import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

features = ["Return", "Momentum10", "MA_ratio", "Volume"]

def load(ticker):
    df = pd.read_csv(f"{ticker}.csv", index_col="Date", parse_dates=True)
    df["Return"] = df["Close"].pct_change()
    df["Momentum10"] = df["Close"] / df["Close"].shift(10) - 1
    df["MA_ratio"] = df["Close"] / df["Close"].rolling(10).mean() - 1
    return df.dropna()

def rmse(e):
    return np.sqrt(np.mean(e**2))

def run(ticker, layer, window):
    keras.utils.set_random_seed(42)
    df = load(ticker)
    n = len(df)
    train = df.iloc[:int(n*0.7)]
    val = df.iloc[int(n*0.7):int(n*0.85)]
    test = df.iloc[int(n*0.85):]
    scaler = StandardScaler().fit(train[features])

    def seq(data):
        s = scaler.transform(data[features])
        X = [s[i-window:i] for i in range(window, len(s))]
        return np.array(X), s[window:, 0]

    X_train, y_train = seq(train)
    X_val, y_val = seq(val)
    X_test, _ = seq(test)

    model = keras.Sequential([
        keras.Input(shape=(window, len(features))),
        layer(32),
        layers.Dropout(0.2),
        layers.Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    early = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
    h = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                  epochs=100, batch_size=32, callbacks=[early], verbose=0)

    pred = model.predict(X_test, verbose=0).flatten()
    ret = pred * scaler.scale_[0] + scaler.mean_[0]
    prev = test["Close"].values[window-1:-1]
    actual = test["Close"].values[window:]
    err = prev * (1 + ret) - actual

    # نوسان ۱۰ روز قبل از هر پیش‌بینی
    vol = test["Return"].rolling(10).std().values[window-1:-1]
    high = vol > np.median(vol)

    return {"ticker": ticker, "model": layer.__name__, "window": window,
            "val_loss": min(h.history["val_loss"]),
            "MAE": np.mean(np.abs(err)), "RMSE": rmse(err),
            "Naive_RMSE": rmse(prev - actual),
            "RMSE_calm": rmse(err[~high]), "RMSE_volatile": rmse(err[high])}

results = []
for t in ["AAPL", "NVDA", "AMZN", "INTC"]:
    for layer in [layers.SimpleRNN, layers.LSTM]:
        for w in [10, 30, 60]:
            results.append(run(t, layer, w))
            print(results[-1]["ticker"], results[-1]["model"], w, "done")

table = pd.DataFrame(results).round(4)
table.to_csv("results.csv", index=False)
print(table.to_string(index=False))