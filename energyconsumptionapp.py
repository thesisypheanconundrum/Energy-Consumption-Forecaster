import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from prophet import Prophet
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# ── Page config ───────────────────────────────────────
st.set_page_config(
    page_title="EnergyIQ",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ EnergyIQ — AI Energy Forecaster")
st.caption("Upload your energy data and get intelligent forecasts")

# ── Sidebar ───────────────────────────────────────────
with st.sidebar:
    st.header("Settings")

    uploaded_file = st.file_uploader(
        "Upload CSV", type=['csv'],
        help="Needs a timestamp column and an energy column"
    )

    st.divider()

    st.subheader("Model Selection")
    model_choice = st.radio(
        "Choose which model to run:",
        ["Auto (let system decide)", "Prophet", "XGBoost", "LSTM"],
        index=0
    )

    st.divider()

    forecast_days = st.selectbox("Forecast horizon (days)", [7, 14, 30])
    cost_per_kwh  = st.number_input("Cost per kWh", value=50, step=5)
    run_button    = st.button("▶ Run Forecast", type="primary")

# ── Helper functions ──────────────────────────────────
def create_xgb_features(df):
    df = df.copy().set_index('timestamp')
    df['hour']       = df.index.hour
    df['dayofweek']  = df.index.dayofweek
    df['month']      = df.index.month
    df['quarter']    = df.index.quarter
    df['is_weekend'] = df['dayofweek'].isin([5,6]).astype(int)
    df['lag_1h']     = df['energy_kwh'].shift(1)
    df['lag_24h']    = df['energy_kwh'].shift(24)
    df['lag_168h']   = df['energy_kwh'].shift(168)
    df['rolling_mean_24h']  = df['energy_kwh'].shift(1).rolling(24).mean()
    df['rolling_std_24h']   = df['energy_kwh'].shift(1).rolling(24).std()
    df['rolling_mean_168h'] = df['energy_kwh'].shift(1).rolling(168).mean()
    return df.dropna()

def make_sequences(data, n_steps=24):
    X, y = [], []
    for i in range(len(data) - n_steps):
        X.append(data[i:i+n_steps, 0])
        y.append(data[i+n_steps, 0])
    return np.array(X), np.array(y)

def auto_select(n_rows):
    if n_rows < 2000:
        return 'Prophet', 'small dataset — Prophet handles limited data best'
    elif n_rows < 50000:
        return 'XGBoost', 'medium dataset — XGBoost with feature engineering'
    else:
        return 'LSTM', 'large dataset — LSTM for deep pattern learning'

# ── Run Prophet ───────────────────────────────────────
def run_prophet(df_raw, forecast_days):
    df_p    = df_raw.rename(columns={'timestamp':'ds','energy_kwh':'y'})
    split   = int(len(df_p) * 0.8)
    p_train = df_p.iloc[:split]
    p_test  = df_p.iloc[split:]

    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=True
    )
    model.fit(p_train)

    future   = model.make_future_dataframe(periods=len(p_test), freq='h')
    forecast = model.predict(future)
    preds    = forecast.tail(len(p_test))['yhat'].values
    mae      = mean_absolute_error(p_test['y'].values, preds)

    return mae, p_test['y'].values, preds, forecast, model

# ── Run XGBoost ───────────────────────────────────────
def run_xgboost(df_raw):
    FEATURES = [
        'hour','dayofweek','month','quarter','is_weekend',
        'lag_1h','lag_24h','lag_168h',
        'rolling_mean_24h','rolling_std_24h','rolling_mean_168h'
    ]
    df_x    = create_xgb_features(df_raw)
    split   = int(len(df_x) * 0.8)
    x_train = df_x.iloc[:split]
    x_test  = df_x.iloc[split:]

    model = XGBRegressor(
        n_estimators=300, learning_rate=0.05,
        max_depth=6, verbosity=0
    )
    model.fit(x_train[FEATURES], x_train['energy_kwh'])
    preds = model.predict(x_test[FEATURES])
    mae   = mean_absolute_error(x_test['energy_kwh'], preds)

    importance = pd.Series(model.feature_importances_, index=FEATURES)

    return mae, x_test['energy_kwh'].values, preds, importance

# ── Run LSTM ──────────────────────────────────────────
def run_lstm(df_raw):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df_raw[['energy_kwh']].values)

    X_seq, y_seq = make_sequences(scaled)
    X_seq  = X_seq.reshape(X_seq.shape[0], X_seq.shape[1], 1)
    split  = int(len(X_seq) * 0.8)

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(24,1)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mae')
    model.fit(X_seq[:split], y_seq[:split],
              epochs=10, batch_size=64, verbose=0)

    preds  = scaler.inverse_transform(model.predict(X_seq[split:]))
    actual = scaler.inverse_transform(y_seq[split:].reshape(-1,1))
    mae    = mean_absolute_error(actual, preds)

    return mae, actual.flatten(), preds.flatten()

# ── Main ──────────────────────────────────────────────
if not run_button or uploaded_file is None:
    st.info("Upload a CSV file, choose a model, and click Run Forecast.")
    st.markdown("""
    **Your CSV needs:**
    - A timestamp column
    - An energy column (kWh or MW)

    **Models available:**
    - **Prophet** — best for smaller data, strong seasonality
    - **XGBoost** — best for medium data, very accurate, fast
    - **LSTM** — best for large data, learns deep patterns
    - **Auto** — system picks based on your data size
    """)
    st.stop()

# ── Load data ─────────────────────────────────────────
df_raw  = pd.read_csv(uploaded_file)
ts_col  = df_raw.select_dtypes(include='object').columns[0]
num_col = df_raw.select_dtypes(include='number').columns[0]

df_raw[ts_col] = pd.to_datetime(df_raw[ts_col])
df_raw = df_raw.rename(columns={ts_col:'timestamp', num_col:'energy_kwh'})
df_raw = df_raw[['timestamp','energy_kwh']].dropna().sort_values('timestamp')
n_rows = len(df_raw)

st.success(f"✅ Loaded {n_rows:,} rows — "
           f"{df_raw['timestamp'].min().date()} to "
           f"{df_raw['timestamp'].max().date()}")

# ── Decide which model to run ─────────────────────────
if model_choice == "Auto (let system decide)":
    chosen, reason = auto_select(n_rows)
    st.info(f"🤖 Auto selected **{chosen}** — {reason}")
else:
    chosen = model_choice
    st.info(f"🎯 Running **{chosen}** as selected")

# ── Run chosen model ──────────────────────────────────
progress = st.progress(0, text=f"Preparing data for {chosen}...")

if chosen == 'Prophet':
    progress.progress(20, text="Prophet: fitting model...")
    mae, actual, preds, forecast, prophet_model = run_prophet(
        df_raw, forecast_days)
    progress.progress(80, text="Prophet: generating forecast...")
    progress.progress(100, text="✅ Done!")

elif chosen == 'XGBoost':
    progress.progress(20, text="XGBoost: engineering features...")
    mae, actual, preds, importance = run_xgboost(df_raw)
    progress.progress(100, text="✅ Done!")

elif chosen == 'LSTM':
    progress.progress(10, text="LSTM: preparing sequences...")
    mae, actual, preds = run_lstm(df_raw)
    progress.progress(100, text="✅ Done!")

mae_pct = mae / df_raw['energy_kwh'].mean() * 100

# ── Results ───────────────────────────────────────────
st.divider()
st.subheader(f"📊 {chosen} Results")

col1, col2, col3 = st.columns(3)
col1.metric("Model",     chosen)
col2.metric("MAE",       f"{mae:,.0f} kWh")
col3.metric("Error %",   f"{mae_pct:.1f}%")

st.divider()

# ── Actual vs predicted ───────────────────────────────
st.subheader("📈 Actual vs Predicted — One Week")
fig, ax = plt.subplots(figsize=(14,5))
ax.plot(actual[:168],  label='Actual',
        color='#1a1a2e', linewidth=1.5)
ax.plot(preds[:168],   label=f'{chosen} Predicted',
        color='#FF5722', linewidth=1.5, linestyle='--')
ax.set_ylabel('Energy (kWh)')
ax.legend()
plt.tight_layout()
st.pyplot(fig)

# ── Model specific extras ─────────────────────────────
if chosen == 'XGBoost':
    st.divider()
    st.subheader("🔍 Feature Importance — What Drives Predictions?")
    fig2, ax2 = plt.subplots(figsize=(10,6))
    importance.sort_values().plot(
        kind='barh', ax=ax2,
        color='steelblue', edgecolor='white')
    ax2.set_xlabel('Importance Score')
    ax2.set_title('What Actually Predicts Energy Consumption?',
                  fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig2)

if chosen == 'Prophet':
    st.divider()
    st.subheader("📉 Forecast Components")
    fig3 = prophet_model.plot_components(forecast)
    st.pyplot(fig3)

# ── Bill estimate ─────────────────────────────────────
st.divider()
st.subheader("💰 Bill Estimate")
avg_daily    = df_raw['energy_kwh'].tail(168).mean() * 24
forecast_kwh = avg_daily * forecast_days
bill         = forecast_kwh * cost_per_kwh

col1, col2, col3 = st.columns(3)
col1.metric("Forecast Period",  f"{forecast_days} days")
col2.metric("Estimated Usage",  f"{forecast_kwh:,.0f} kWh")
col3.metric("Estimated Cost",   f"{bill:,.0f}")