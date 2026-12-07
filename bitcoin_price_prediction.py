import os
import warnings
import itertools

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose

import tensorflow as tf

SEED = 42
TRAIN_RATIO = 0.80
N_LAGS = 7
WINDOW = 60
FORECAST_DAYS = 30

BASE = os.path.dirname(os.path.abspath(__file__))
RAW_FILE = os.path.join(BASE, "coin_Bitcoin.csv")
CLEAN_FILE = os.path.join(BASE, "bitcoin_clean.csv")
FIG_DIR = os.path.join(BASE, "figures")
RES_DIR = os.path.join(BASE, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.keras.utils.set_random_seed(SEED)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.bbox"] = "tight"

def save_fig(name):
    plt.savefig(os.path.join(FIG_DIR, name))
    plt.close()

def evaluate(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MAPE (%)": np.mean(np.abs((y_true - y_pred) / y_true)) * 100,
        "R2": r2_score(y_true, y_pred),
    }

def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

section("1. DATA DESCRIPTION")

raw = pd.read_csv(RAW_FILE)
print("Raw shape:", raw.shape)
print("\nColumns and types:")
print(raw.dtypes)
print("\nFirst rows:")
print(raw.head())

section("2. DATA PREPARATION")

df = raw.copy()
df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
df = df.sort_values("Date").reset_index(drop=True)

df = df.drop(columns=["SNo", "Name", "Symbol"])

print("Missing values per column:")
print(df.isna().sum())
print("Duplicated dates:", df["Date"].duplicated().sum())

full_range = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
missing_days = full_range.difference(df["Date"])
print("Calendar days in range:", len(full_range), "| rows:", len(df),
      "| missing days:", len(missing_days))

zero_vol = (df["Volume"] == 0).sum()
print("Rows with Volume = 0:", zero_vol)
df.loc[df["Volume"] == 0, "Volume"] = np.nan

bad_rows = df[(df["High"] < df["Low"]) | (df["Close"] <= 0)]
print("Rows failing High>=Low / Close>0 checks:", len(bad_rows))

df = df.set_index("Date").asfreq("D")
df[["Open", "High", "Low", "Close", "Marketcap"]] = \
    df[["Open", "High", "Low", "Close", "Marketcap"]].interpolate(method="time")

df["Return"] = df["Close"].pct_change()
df["LogClose"] = np.log(df["Close"])
df["LogReturn"] = df["LogClose"].diff()
df["MA30"] = df["Close"].rolling(30).mean()
df["MA200"] = df["Close"].rolling(200).mean()
df["Volatility30"] = df["Return"].rolling(30).std() * np.sqrt(365)

df.reset_index().to_csv(CLEAN_FILE, index=False)
print("Clean dataset saved:", CLEAN_FILE, "| shape:", df.shape)
print("Period:", df.index.min().date(), "to", df.index.max().date())

section("3. EXPLORATORY DATA ANALYSIS")

desc = df[["Open", "High", "Low", "Close", "Volume", "Marketcap", "Return"]].describe().T
desc["skew"] = df[["Open", "High", "Low", "Close", "Volume", "Marketcap", "Return"]].skew()
desc["kurtosis"] = df[["Open", "High", "Low", "Close", "Volume", "Marketcap", "Return"]].kurt()
print(desc.round(4))
desc.round(4).to_csv(os.path.join(RES_DIR, "descriptive_stats.csv"))

yearly = df["Close"].resample("YE").agg(["mean", "min", "max", "last"])
yearly["yearly_return_%"] = yearly["last"].pct_change() * 100
yearly.index = yearly.index.year
print("\nYearly summary of the closing price:")
print(yearly.round(2))
yearly.round(2).to_csv(os.path.join(RES_DIR, "yearly_summary.csv"))

fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
ax[0].plot(df.index, df["Close"], color="#f2a900", lw=1, label="Close")
ax[0].plot(df.index, df["MA30"], color="#1f77b4", lw=1, label="30-day MA")
ax[0].plot(df.index, df["MA200"], color="#d62728", lw=1, label="200-day MA")
ax[0].set_title("Bitcoin daily closing price (USD)")
ax[0].set_ylabel("USD")
ax[0].legend()
ax[1].plot(df.index, df["Close"], color="#f2a900", lw=1)
ax[1].set_yscale("log")
ax[1].set_title("Bitcoin closing price - log scale")
ax[1].set_ylabel("USD (log)")
save_fig("01_price_history.png")

fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
ax[0].plot(df.index, df["Volume"] / 1e9, color="#2ca02c", lw=0.8)
ax[0].set_title("Daily trading volume (billion USD)")
ax[1].plot(df.index, df["Marketcap"] / 1e9, color="#9467bd", lw=0.8)
ax[1].set_title("Market capitalisation (billion USD)")
save_fig("02_volume_marketcap.png")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
sns.histplot(df["Return"].dropna() * 100, bins=120, kde=True, ax=ax[0], color="#1f77b4")
ax[0].set_title("Distribution of daily returns (%)")
ax[0].set_xlabel("Daily return (%)")
sns.boxplot(x=df["Return"].dropna() * 100, ax=ax[1], color="#ff7f0e")
ax[1].set_title("Boxplot of daily returns (%)")
ax[1].set_xlabel("Daily return (%)")
save_fig("03_returns_distribution.png")

plt.figure(figsize=(12, 4))
plt.plot(df.index, df["Volatility30"] * 100, color="#d62728", lw=1)
plt.title("30-day rolling annualised volatility (%)")
plt.ylabel("%")
save_fig("04_rolling_volatility.png")

plt.figure(figsize=(7, 5.5))
corr = df[["Open", "High", "Low", "Close", "Volume", "Marketcap"]].corr()
sns.heatmap(corr, annot=True, fmt=".3f", cmap="YlOrBr", square=True)
plt.title("Correlation matrix")
save_fig("05_correlation.png")
print("\nCorrelation matrix:")
print(corr.round(3))

plt.figure(figsize=(12, 4.5))
tmp = df[["Close"]].copy()
tmp["Year"] = tmp.index.year
sns.boxplot(data=tmp, x="Year", y="Close", color="#f2a900")
plt.yscale("log")
plt.title("Closing price by year (log scale)")
save_fig("06_yearly_boxplot.png")

def adf_report(series, name):
    stat, p, lags, nobs, crit, _ = adfuller(series.dropna(), autolag="AIC")
    verdict = "stationary" if p < 0.05 else "NOT stationary"
    print(f"ADF {name:<22} stat={stat:9.4f}  p-value={p:.4f}  -> {verdict}")
    return {"Series": name, "ADF statistic": stat, "p-value": p,
            "Critical 5%": crit["5%"], "Result": verdict}

adf_rows = [
    adf_report(df["Close"], "Close"),
    adf_report(df["LogClose"], "log(Close)"),
    adf_report(df["LogClose"].diff(), "diff log(Close)"),
]
pd.DataFrame(adf_rows).round(4).to_csv(os.path.join(RES_DIR, "adf_tests.csv"), index=False)

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
plot_acf(df["LogClose"].diff().dropna(), lags=40, ax=ax[0])
plot_pacf(df["LogClose"].diff().dropna(), lags=40, ax=ax[1], method="ywm")
ax[0].set_title("ACF - differenced log price")
ax[1].set_title("PACF - differenced log price")
save_fig("07_acf_pacf.png")

dec = seasonal_decompose(df["LogClose"].iloc[-730:], model="additive", period=7)
fig = dec.plot()
fig.set_size_inches(12, 8)
fig.suptitle("Seasonal decomposition of log(Close) - last two years, period = 7", y=1.01)
save_fig("08_decomposition.png")

section("4. TRAIN / TEST SPLIT")

close = df["Close"]
split_idx = int(len(close) * TRAIN_RATIO)
split_date = close.index[split_idx]
train_close = close.iloc[:split_idx]
test_close = close.iloc[split_idx:]
print(f"Train: {train_close.index.min().date()} -> {train_close.index.max().date()} "
      f"({len(train_close)} days)")
print(f"Test : {test_close.index.min().date()} -> {test_close.index.max().date()} "
      f"({len(test_close)} days)")
print(f"Train max price: {train_close.max():,.0f}  |  Test max price: {test_close.max():,.0f}")

plt.figure(figsize=(12, 4.5))
plt.plot(train_close.index, train_close, label="Training set (80%)", color="#1f77b4")
plt.plot(test_close.index, test_close, label="Test set (20%)", color="#ff7f0e")
plt.axvline(split_date, color="k", ls="--", lw=1)
plt.title("Chronological train / test split")
plt.ylabel("USD")
plt.legend()
save_fig("09_train_test_split.png")

results = {}
predictions = pd.DataFrame({"Actual": test_close})

naive_pred = close.shift(1).loc[test_close.index]
results["Naive (persistence)"] = evaluate(test_close, naive_pred)
predictions["Naive"] = naive_pred

section("5. REGRESSION MODELS")

feat = pd.DataFrame(index=df.index)
for lag in range(1, N_LAGS + 1):
    feat[f"lag_{lag}"] = close.shift(lag)
feat["ma_7"] = close.shift(1).rolling(7).mean()
feat["ma_30"] = close.shift(1).rolling(30).mean()
feat["std_7"] = close.shift(1).rolling(7).std()
feat["high_lag1"] = df["High"].shift(1)
feat["low_lag1"] = df["Low"].shift(1)
feat["open_lag1"] = df["Open"].shift(1)
feat["target"] = close
feat = feat.dropna()

X_cols = [c for c in feat.columns if c != "target"]
X_train = feat.loc[feat.index < split_date, X_cols]
y_train = feat.loc[feat.index < split_date, "target"]
X_test = feat.loc[feat.index >= split_date, X_cols]
y_test = feat.loc[feat.index >= split_date, "target"]
print("Regression features:", X_cols)
print("Train samples:", len(X_train), "| test samples:", len(X_test))

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = pd.Series(lr.predict(X_test), index=X_test.index)
results["Linear Regression"] = evaluate(y_test, lr_pred)
predictions["Linear Regression"] = lr_pred
coef = pd.Series(lr.coef_, index=X_cols).sort_values(key=np.abs, ascending=False)
print("\nLinear regression intercept:", round(lr.intercept_, 4))
print("Coefficients:")
print(coef.round(4))
coef.round(6).to_csv(os.path.join(RES_DIR, "linear_regression_coefficients.csv"),
                     header=["coefficient"])

rf = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=SEED, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = pd.Series(rf.predict(X_test), index=X_test.index)
results["Random Forest Regression"] = evaluate(y_test, rf_pred)
predictions["Random Forest"] = rf_pred
imp = pd.Series(rf.feature_importances_, index=X_cols).sort_values(ascending=False)
print("\nRandom forest feature importance:")
print(imp.round(4))

for name in ["Linear Regression", "Random Forest Regression"]:
    print(f"{name:<26}", {k: round(v, 4) for k, v in results[name].items()})

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(y_test.index, y_test, label="Actual", color="black", lw=1.2)
ax.plot(lr_pred.index, lr_pred, label="Linear Regression", color="#1f77b4", lw=1)
ax.plot(rf_pred.index, rf_pred, label="Random Forest", color="#2ca02c", lw=1)
ax.axhline(y_train.max(), color="gray", ls=":", lw=1, label="Max price seen in training")
ax.set_title("Regression models - actual vs predicted (test set)")
ax.set_ylabel("USD")
ax.legend()
save_fig("10_regression_predictions.png")

section("6. ARIMA")

log_close = np.log(close)
log_train = log_close.iloc[:split_idx]

aic_rows = []
for p, q in itertools.product(range(0, 4), range(0, 4)):
    try:
        m = ARIMA(log_train, order=(p, 1, q)).fit()
        aic_rows.append({"p": p, "d": 1, "q": q, "AIC": m.aic, "BIC": m.bic})
    except Exception:
        continue
aic_table = pd.DataFrame(aic_rows).sort_values("AIC").reset_index(drop=True)
print("Top 5 ARIMA orders by AIC:")
print(aic_table.head().round(2))
aic_table.round(3).to_csv(os.path.join(RES_DIR, "arima_order_selection.csv"), index=False)

best_order = tuple(int(v) for v in aic_table.loc[0, ["p", "d", "q"]])
print("Selected order:", best_order)

arima_fit = ARIMA(log_train, order=best_order).fit()
print(arima_fit.summary())
with open(os.path.join(RES_DIR, "arima_summary.txt"), "w") as f:
    f.write(str(arima_fit.summary()))

fig = arima_fit.plot_diagnostics(figsize=(12, 8))
fig.suptitle(f"ARIMA{best_order} residual diagnostics", y=1.01)
save_fig("11_arima_diagnostics.png")

arima_full = arima_fit.apply(log_close)
arima_log_pred = arima_full.predict(start=split_date, end=close.index[-1])
arima_pred = np.exp(arima_log_pred)
results[f"ARIMA{best_order}"] = evaluate(test_close, arima_pred)
predictions["ARIMA"] = arima_pred
print(f"ARIMA{best_order}", {k: round(v, 4) for k, v in results[f"ARIMA{best_order}"].items()})

static_fc = arima_fit.get_forecast(steps=len(test_close))
static_mean = np.exp(static_fc.predicted_mean)
static_ci = np.exp(static_fc.conf_int())

fig, ax = plt.subplots(2, 1, figsize=(12, 9))
ax[0].plot(test_close.index, test_close, label="Actual", color="black", lw=1.2)
ax[0].plot(arima_pred.index, arima_pred, label=f"ARIMA{best_order} one-step", color="#d62728", lw=1)
ax[0].set_title(f"ARIMA{best_order} - walk-forward one-day-ahead forecast (test set)")
ax[0].set_ylabel("USD")
ax[0].legend()
ax[1].plot(train_close.index[-365:], train_close.iloc[-365:], color="#1f77b4", label="Training data")
ax[1].plot(test_close.index, test_close, color="black", lw=1, label="Actual")
ax[1].plot(static_mean.index, static_mean, color="#d62728", label="Multi-step forecast")
ax[1].fill_between(static_ci.index, static_ci.iloc[:, 0], static_ci.iloc[:, 1],
                   color="#d62728", alpha=0.15, label="95% interval")
ax[1].set_yscale("log")
ax[1].set_title("ARIMA multi-step forecast from end of training (no updating)")
ax[1].legend()
save_fig("12_arima_predictions.png")

section("7. LSTM")

lv = log_close.values
X_seq, y_seq, seq_dates, prev_price = [], [], [], []
for i in range(WINDOW, len(lv)):
    X_seq.append(lv[i - WINDOW:i] - lv[i - 1])
    y_seq.append(lv[i] - lv[i - 1])
    seq_dates.append(close.index[i])
    prev_price.append(close.iloc[i - 1])
X_seq = np.array(X_seq)
y_seq = np.array(y_seq)
seq_dates = pd.DatetimeIndex(seq_dates)
prev_price = np.array(prev_price)

train_mask = seq_dates < split_date
x_scale = np.abs(X_seq[train_mask]).max()
y_scale = np.abs(y_seq[train_mask]).max()
X_seq = (X_seq / x_scale).reshape(-1, WINDOW, 1)
y_seq = y_seq / y_scale
print(f"Input scale factor: {x_scale:.4f} | target scale factor: {y_scale:.4f}")

is_train = seq_dates < split_date
X_tr, y_tr = X_seq[is_train], y_seq[is_train]
X_te, y_te = X_seq[~is_train], y_seq[~is_train]
print("LSTM train sequences:", X_tr.shape, "| test sequences:", X_te.shape)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(WINDOW, 1)),
    tf.keras.layers.LSTM(64, return_sequences=True),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1),
])
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
model.summary()

early = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                         restore_best_weights=True)
history = model.fit(X_tr, y_tr, epochs=100, batch_size=32, validation_split=0.1,
                    shuffle=False, callbacks=[early], verbose=2)
print("Epochs trained:", len(history.history["loss"]))

lstm_ret_pred = model.predict(X_te, verbose=0).flatten() * y_scale
lstm_pred = pd.Series(prev_price[~is_train] * np.exp(lstm_ret_pred),
                      index=seq_dates[~is_train])
results["LSTM"] = evaluate(test_close.loc[lstm_pred.index], lstm_pred)
predictions["LSTM"] = lstm_pred
print("LSTM", {k: round(v, 4) for k, v in results["LSTM"].items()})

plt.figure(figsize=(9, 4))
plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.title("LSTM training history (MSE on scaled next-day log return)")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.legend()
save_fig("13_lstm_loss.png")

plt.figure(figsize=(12, 5))
plt.plot(test_close.index, test_close, label="Actual", color="black", lw=1.2)
plt.plot(lstm_pred.index, lstm_pred, label="LSTM", color="#9467bd", lw=1)
plt.title("LSTM - actual vs predicted (test set)")
plt.ylabel("USD")
plt.legend()
save_fig("14_lstm_predictions.png")

section("8. MODEL COMPARISON")

metrics = pd.DataFrame(results).T.sort_values("RMSE")
print(metrics.round(4))
metrics.round(4).to_csv(os.path.join(RES_DIR, "metrics.csv"), index_label="Model")
predictions.round(2).to_csv(os.path.join(RES_DIR, "predictions.csv"), index_label="Date")

direction = {}
prev = close.shift(1).loc[test_close.index]
true_dir = np.sign(test_close - prev)
for col in ["Linear Regression", "Random Forest", "ARIMA", "LSTM"]:
    pred_dir = np.sign(predictions[col] - prev)
    mask = predictions[col].notna() & (true_dir != 0)
    direction[col] = (pred_dir[mask] == true_dir[mask]).mean() * 100
direction = pd.Series(direction, name="Direction accuracy (%)")
print("\nDirection accuracy (%):")
print(direction.round(2))
direction.round(2).to_csv(os.path.join(RES_DIR, "direction_accuracy.csv"))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
colors = sns.color_palette("Set2", len(metrics))
for a, m in zip(ax, ["RMSE", "MAE", "MAPE (%)"]):
    a.barh(metrics.index, metrics[m], color=colors)
    a.set_title(m)
    a.invert_yaxis()
    for i, v in enumerate(metrics[m]):
        a.text(v, i, f" {v:,.1f}" if m != "MAPE (%)" else f" {v:.2f}", va="center", fontsize=8)
ax[1].set_yticklabels([])
ax[2].set_yticklabels([])
plt.suptitle("Test-set error by model (lower is better)")
save_fig("15_metrics_comparison.png")

last = predictions.iloc[-120:]
plt.figure(figsize=(12, 5.5))
plt.plot(last.index, last["Actual"], label="Actual", color="black", lw=2)
for col, c in zip(["Linear Regression", "Random Forest", "ARIMA", "LSTM"],
                  ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]):
    plt.plot(last.index, last[col], label=col, color=c, lw=1)
plt.title("All models - last 120 days of the test set")
plt.ylabel("USD")
plt.legend()
save_fig("16_all_models_zoom.png")

plt.figure(figsize=(12, 4.5))
for col, c in zip(["Linear Regression", "ARIMA", "LSTM"], ["#1f77b4", "#d62728", "#9467bd"]):
    err = (predictions[col] - predictions["Actual"]).abs().rolling(30).mean()
    plt.plot(err.index, err, label=col, color=c, lw=1)
plt.title("30-day rolling mean absolute error on the test set")
plt.ylabel("USD")
plt.legend()
save_fig("17_rolling_error.png")

section("9. FUTURE FORECAST")

final_arima = ARIMA(log_close, order=best_order).fit()
fc = final_arima.get_forecast(steps=FORECAST_DAYS)
fc_mean = np.exp(fc.predicted_mean)
fc_ci = np.exp(fc.conf_int(alpha=0.05))
future = pd.DataFrame({"Forecast": fc_mean, "Lower 95%": fc_ci.iloc[:, 0],
                       "Upper 95%": fc_ci.iloc[:, 1]})
print(future.round(2).iloc[[0, 6, 13, 29]])
future.round(2).to_csv(os.path.join(RES_DIR, "future_forecast_30d.csv"), index_label="Date")

plt.figure(figsize=(12, 4.5))
plt.plot(close.index[-180:], close.iloc[-180:], color="black", label="Observed")
plt.plot(future.index, future["Forecast"], color="#d62728", label="ARIMA forecast")
plt.fill_between(future.index, future["Lower 95%"], future["Upper 95%"],
                 color="#d62728", alpha=0.15, label="95% interval")
plt.title(f"Next {FORECAST_DAYS} days forecast - ARIMA{best_order} fitted on full data")
plt.ylabel("USD")
plt.legend()
save_fig("18_future_forecast.png")

section("DONE")
print("Best model by RMSE:", metrics.index[0])
print("Figures saved in:", FIG_DIR)
print("Results saved in:", RES_DIR)
