import json
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from xgboost import XGBRegressor

from src.data_fetcher import build_clean_dataset
from src.features import build_feature_table, prepare_training_data

st.set_page_config(
    page_title="Prediksi Harga Emas XAU/USD",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# CSS ringan agar tampilan modern, bersih, dan rapi di HP maupun desktop
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 14px 16px;
        border-radius: 12px;
    }
    .info-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        background-color: rgba(212, 175, 55, 0.15);
        border: 1px solid rgba(212, 175, 55, 0.4);
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=3600, show_spinner="Mengambil data pasar terbaru...")
def load_market_data():
    return build_clean_dataset("data/dataset_emas_harian.csv")


@st.cache_data(show_spinner="Melatih model hingga H-1 dan menghitung prediksi...")
def run_walk_forward_prediction(df: pd.DataFrame, target_date):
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

    importance_df = (
        pd.DataFrame(
            {"fitur": X_train.columns, "bobot": model.feature_importances_}
        )
        .sort_values("bobot", ascending=False)
        .head(8)
    )

    return {
        "h1_date": h1_date,
        "prev_close": prev_close,
        "pred_return_pct": pred_return * 100,
        "pred_close": pred_close,
        "train_rows": len(X_train),
        "importance": importance_df,
    }


@st.cache_data(show_spinner="Menjalankan uji mundur 10 hari bursa terakhir...")
def evaluate_recent_trading_days(df: pd.DataFrame, wib_today, n_days: int = 10):
    past_dates = [d for d in df.index if d < wib_today][-n_days:]
    rows = []
    for d in past_dates:
        res = run_walk_forward_prediction(df, d)
        actual = float(df.loc[d, "xauusd"])
        err_usd = res["pred_close"] - actual
        err_pct = abs(err_usd) / actual * 100
        actual_dir = actual >= res["prev_close"]
        pred_dir = res["pred_close"] >= res["prev_close"]
        rows.append(
            {
                "Tanggal": d,
                "Penutupan H-1": round(res["prev_close"], 2),
                "Prediksi (USD)": round(res["pred_close"], 2),
                "Aktual (USD)": round(actual, 2),
                "Selisih (USD)": round(err_usd, 2),
                "Error (%)": round(err_pct, 2),
                "Arah Benar": "Ya" if actual_dir == pred_dir else "Tidak",
            }
        )
    return pd.DataFrame(rows)


# Header utama
st.markdown('<span class="info-pill">XGBoost Walk-Forward • XAU/USD</span>', unsafe_allow_html=True)
st.title("Prediksi Harga Emas Harian")
st.caption("Menggunakan data historis XAU/USD, Indeks Dolar (DXY), Minyak WTI, dan Batu Bara hingga H-1.")

df = load_market_data()
wib_now = datetime.now(timezone(timedelta(hours=7))).date()
min_date = wib_now - timedelta(days=30)

if "target_date" not in st.session_state:
    st.session_state.target_date = wib_now

# Bar kontrol yang rapi di HP maupun desktop
ctrl_col1, ctrl_col2 = st.columns([2, 3])
with ctrl_col1:
    target_date = st.date_input(
        "Pilih Tanggal Prediksi (Maks. 30 Hari Lalu)",
        value=st.session_state.target_date,
        min_value=min_date,
        max_value=wib_now,
    )
    st.session_state.target_date = target_date

with ctrl_col2:
    st.write("Pilih Cepat:")
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Hari Ini", use_container_width=True):
        st.session_state.target_date = wib_now
        st.rerun()
    if b2.button("7 Hari Lalu", use_container_width=True):
        st.session_state.target_date = wib_now - timedelta(days=7)
        st.rerun()
    if b3.button("14 Hari Lalu", use_container_width=True):
        st.session_state.target_date = wib_now - timedelta(days=14)
        st.rerun()
    if b4.button("Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

if target_date.weekday() >= 5:
    st.warning("Pasar XAU/USD tutup pada hari Sabtu dan Minggu. Silakan pilih hari kerja (Senin–Jumat).")
    st.stop()

result = run_walk_forward_prediction(df, target_date)

# 3 Tab sederhana agar layar HP tidak penuh
tab1, tab2, tab3 = st.tabs(["Prediksi & Grafik", "Penggerak Model", "Uji 10 Hari Terakhir"])

with tab1:
    m1, m2, m3 = st.columns(3)
    m1.metric(
        label=f"Penutupan H-1 ({result['h1_date']})",
        value=f"${result['prev_close']:,.2f}",
    )
    m2.metric(
        label=f"Prediksi ({target_date})",
        value=f"${result['pred_close']:,.2f}",
        delta=f"{result['pred_return_pct']:+.2f}%",
    )

    if target_date < wib_now and target_date in df.index:
        actual_close = float(df.loc[target_date, "xauusd"])
        error_usd = result["pred_close"] - actual_close
        error_pct = abs(error_usd) / actual_close * 100
        m3.metric(
            label="Harga Penutupan Asli",
            value=f"${actual_close:,.2f}",
            delta=f"Selisih: {error_usd:+.2f} ({error_pct:.2f}%)",
            delta_color="off",
        )
    else:
        m3.metric(
            label="Data Latih Dipakai",
            value=f"{result['train_rows']:,} hari",
        )

    rentang = st.radio(
        "Rentang Grafik",
        options=["1 Bulan", "3 Bulan", "6 Bulan", "1 Tahun"],
        index=1,
        horizontal=True,
    )
    days_map = {"1 Bulan": 22, "3 Bulan": 66, "6 Bulan": 132, "1 Tahun": 260}
    recent_df = df[df.index <= target_date].tail(days_map[rentang])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recent_df.index,
            y=recent_df["xauusd"],
            mode="lines",
            name="Harga Aktual",
            line=dict(color="#D4AF37", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[target_date],
            y=[result["pred_close"]],
            mode="markers",
            name="Prediksi Target",
            marker=dict(size=12, color="#EF4444", symbol="star"),
        )
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        yaxis_title="USD / oz",
        height=380,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with tab2:
    st.subheader("Fitur Paling Berpengaruh pada Prediksi Ini")
    imp = result["importance"].sort_values("bobot", ascending=True)
    fig_imp = go.Figure(
        go.Bar(
            x=imp["bobot"],
            y=imp["fitur"],
            orientation="h",
            marker_color="#D4AF37",
        )
    )
    fig_imp.update_layout(
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Tingkat Pengaruh (Feature Importance)",
        height=320,
    )
    st.plotly_chart(fig_imp, use_container_width=True, config={"displayModeBar": False})

    st.subheader("Data Pasar Terakhir yang Dipakai (s.d. H-1)")
    latest_market = df[df.index < target_date].tail(5).sort_index(ascending=False)
    st.dataframe(latest_market, use_container_width=True)

    if os.path.exists("models/metrics.json"):
        with open("models/metrics.json", "r", encoding="utf-8") as f:
            metrics = json.load(f)
        st.info(
            f"Evaluasi mingguan terakhir ({metrics['last_trained']}): "
            f"RMSE **USD {metrics['rmse_usd']}** | MAE **USD {metrics['mae_usd']}** | MAPE **{metrics['mape_percent']}%**"
        )

with tab3:
    st.write("Uji performa nyata model pada **10 hari perdagangan terakhir** tanpa melihat data masa depan:")
    if st.button("Jalankan Uji 10 Hari Terakhir", type="primary"):
        bt_df = evaluate_recent_trading_days(df, wib_now, n_days=10)
        avg_mape = bt_df["Error (%)"].mean()
        dir_acc = (bt_df["Arah Benar"] == "Ya").mean() * 100

        c1, c2 = st.columns(2)
        c1.metric("Rata-rata Error (MAPE 10 Hari)", f"{avg_mape:.2f}%")
        c2.metric("Ketepatan Arah Naik/Turun", f"{dir_acc:.0f}%")

        fig_bt = go.Figure()
        fig_bt.add_trace(go.Scatter(x=bt_df["Tanggal"], y=bt_df["Aktual (USD)"], mode="lines+markers", name="Aktual"))
        fig_bt.add_trace(go.Scatter(x=bt_df["Tanggal"], y=bt_df["Prediksi (USD)"], mode="lines+markers", name="Prediksi", line=dict(dash="dash")))
        fig_bt.update_layout(
            margin=dict(l=10, r=10, t=35, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified",
            height=340,
        )
        st.plotly_chart(fig_bt, use_container_width=True, config={"displayModeBar": False})
        st.dataframe(bt_df, use_container_width=True, hide_index=True)