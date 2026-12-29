import pandas as pd
import matplotlib.pyplot as plt

# 1) خوندن و بررسی داده
df = pd.read_csv("AAPL.csv", index_col="Date", parse_dates=True)
print(df.head())
print(df.describe())
print(df.isna().sum())
df["Close"].plot(title="AAPL Close")
plt.show()

# 2) درصد تغییر روزانه
df["Return"] = df["Close"].pct_change()
print(df["Return"].describe())
df["Return"].plot(title="AAPL Daily Return")
plt.show()

# 3) ساخت featureها
df["MA10"] = df["Close"].rolling(10).mean()
df["Momentum10"] = df["Close"] / df["Close"].shift(10) - 1
df["MA_ratio"] = df["Close"] / df["MA10"] - 1
df = df.dropna()
print(df.tail())

# 4) تقسیم داده به ترتیب زمان
n = len(df)
train = df.iloc[:int(n*0.7)]
val = df.iloc[int(n*0.7):int(n*0.85)]
test = df.iloc[int(n*0.85):]
print(len(train), len(val), len(test))

# 5) نرمال‌سازی و ساخت sequence
import numpy as np
from sklearn.preprocessing import StandardScaler

features = ["Return", "Momentum10", "MA_ratio", "Volume"]
scaler = StandardScaler()
scaler.fit(train[features])   # فقط روی train

def make_sequences(data, window=30):
    scaled = scaler.transform(data[features])
    X, y = [], []
    for i in range(window, len(scaled)):
        X.append(scaled[i-window:i])  # 30 روز قبل
        y.append(scaled[i, 0])        # Return روز بعدش
    return np.array(X), np.array(y)

X_train, y_train = make_sequences(train)
X_val, y_val = make_sequences(val)
X_test, y_test = make_sequences(test)
print(X_train.shape, X_val.shape, X_test.shape)

# 6) مدل LSTM
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)

model = keras.Sequential([
    keras.Input(shape=(30, len(features))),
    layers.LSTM(32),
    layers.Dropout(0.2),
    layers.Dense(1)
])
model.compile(optimizer="adam", loss="mse")

early = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)

model.fit(X_train, y_train,
          validation_data=(X_val, y_val),
          epochs=100, batch_size=32,
          callbacks=[early])

# 7) ارزیابی به دلار و مقایسه با RNN
def evaluate(name, price_pred, actual):
    err = price_pred - actual
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err**2))
    print(f"{name}: MAE={mae:.2f}  RMSE={rmse:.2f}")

def to_price(m):
    pred = m.predict(X_test).flatten()
    ret = pred * scaler.scale_[0] + scaler.mean_[0]  # برگرداندن نرمال‌سازی
    return prev_close * (1 + ret)

prev_close = test["Close"].values[29:-1]  # قیمت روز قبل
actual = test["Close"].values[30:]        # قیمت واقعی

rnn = keras.Sequential([
    keras.Input(shape=(30, len(features))),
    layers.SimpleRNN(32),
    layers.Dropout(0.2),
    layers.Dense(1)
])
rnn.compile(optimizer="adam", loss="mse")
rnn.fit(X_train, y_train, validation_data=(X_val, y_val),
        epochs=100, batch_size=32, callbacks=[early], verbose=0)

evaluate("Naive", prev_close, actual)
evaluate("LSTM", to_price(model), actual)
evaluate("RNN", to_price(rnn), actual)