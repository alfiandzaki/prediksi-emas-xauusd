import json
import os
from datetime import datetime, timedelta, timezone

import plotly.graph_objects as go
import streamlit as st
from xgboost import XGBRegressor

from src.data_fetcher import build_clean_dataset
from src.features import build_feature_table, prepare_training_data

st.set_page_config(page_title="Prediksi Harga Emas XAU/USD", layout="wide")


@st.cache_data(ttl=3600, show_spinner="Mengambil data pasar terbaru...")
def load_market_data():
    return build_clean_dataset("data/dataset_emas_harian.csv")


@st.cache_data(show_spinner="Melatih model hingga H-1 dan menghitung prediksi...")
def run_walk_forward_prediction(df, target_date):
    # Potong data ketat hanya sampai sebelum tanggal target (H-1)
    df_until_h1 = df[df.index < target_date].copy()
    if len(df_until_h1) < 60:
        raise ValueError("Data historis sebelum tanggal yang dipilih terlalu sedikit.")

    X_train, y_train, _ = prepare_training_data(df_until_h1)

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_train, y_train)

    feat_table = build_feature_table(df_until_h1).dropna()
    latest_row = feat_table.iloc[[-1]]
    h1_date = latest_row.index[0]
    prev_close = float(latest_row["prev_close"].iloc[0])

    pred_return = float(model.predict(latest_row[X_train.columns])[0])
    pred_close = prev_close * (1.0 + pred_return)

    return {
        "h1_date": h1_date,
        "prev_close": prev_close,
        "pred_return_pct": pred_return * 100,
        "pred_close": pred_close,
        "train_rows": len(X_train),
    }


st.title("Prediksi Harga Penutupan Harian Emas (XAU/USD)")
st.caption("Model XGBoost dengan variabel historis XAU/USD, Indeks Dolar (DXY), Minyak WTI, dan Batu Bara.")

df = load_market_data()
wib_now = datetime.now(timezone(timedelta(hours=7))).date()
min_date = wib_now - timedelta(days=30)

# Sidebar informasi evaluasi mingguan dari models/metrics.json
with st.sidebar:
    st.header("Pengaturan Uji & Prediksi")
    target_date = st.date_input(
        "Pilih Tanggal Target (Maks. 30 Hari Terakhir)",
        value=wib_now,
        min_value=min_date,
        max_value=wib_now,
    )

    if os.path.exists("models/metrics.json"):
        with open("models/metrics.json", "r", encoding="utf-8") as f:
            metrics = json.load(f)
        st.divider()
        st.subheader("Evaluasi Model Mingguan")
        st.write(f"Terakhir dilatih: **{metrics['last_trained']}**")
        st.write(f"RMSE Uji: **USD {metrics['rmse_usd']}**")
        st.write(f"MAE Uji: **USD {metrics['mae_usd']}**")
        st.write(f"MAPE Uji: **{metrics['mape_percent']}%**")

# Cek jika tanggal yang dipilih jatuh pada akhir pekan
if target_date.weekday() >= 5:
    st.warning("Pasar XAU/USD tutup pada hari Sabtu dan Minggu. Silakan pilih hari kerja (Senin–Jumat).")
else:
    result = run_walk_forward_prediction(df, target_date)

    st.subheader(f"Hasil Prediksi untuk Tanggal: {target_date}")
    col1, col2, col3 = st.columns(3)

    col1.metric(
        label=f"Penutupan H-1 ({result['h1_date']})",
        value=f"USD {result['prev_close']:,.2f}",
    )
    col2.metric(
        label="Prediksi Penutupan Target",
        value=f"USD {result['pred_close']:,.2f}",
        delta=f"{result['pred_return_pct']:+.2f}%",
    )

    # Jika tanggal target sudah lewat dan ada di data historis, tampilkan perbandingan aktual
    if target_date < wib_now and target_date in df.index:
        actual_close = float(df.loc[target_date, "xauusd"])
        error_usd = result["pred_close"] - actual_close
        error_pct = abs(error_usd) / actual_close * 100
        col3.metric(
            label="Harga Penutupan Asli",
            value=f"USD {actual_close:,.2f}",
            delta=f"Selisih: {error_usd:+.2f} ({error_pct:.2f}%)",
            delta_color="off",
        )
    else:
        col3.metric(
            label="Jumlah Data Latih (s.d. H-1)",
            value=f"{result['train_rows']} hari bursa",
        )

    # Grafik 60 hari terakhir hingga H-1 + titik prediksi
    recent_df = df[df.index <= target_date].tail(60)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=recent_df.index,
        y=recent_df["xauusd"],
        mode="lines+markers",
        name="Harga Penutupan Asli",
    ))
    fig.add_trace(go.Scatter(
        x=[target_date],
        y=[result["pred_close"]],
        mode="markers",
        marker=dict(size=12, color="red", symbol="star"),
        name="Prediksi Model",
    ))
    fig.update_layout(
        title="Pergerakan XAU/USD (60 Hari Terakhir) & Titik Prediksi",
        xaxis_title="Tanggal",
        yaxis_title="Harga (USD)",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)