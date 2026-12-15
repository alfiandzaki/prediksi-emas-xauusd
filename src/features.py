import numpy as np
import pandas as pd


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mengubah data harga harian menjadi fitur teknikal & makro untuk XGBoost."""
    data = df.copy().sort_index()
    cols = ["xauusd", "dxy", "oil_wti", "coal"]

    feat = pd.DataFrame(index=data.index)
    feat["prev_close"] = data["xauusd"]

    # 1. Return harian & lag 1-5 hari ke belakang untuk tiap variabel
    for col in cols:
        daily_ret = data[col].pct_change()
        for lag in range(0, 5):
            feat[f"{col}_ret_lag{lag}"] = daily_ret.shift(lag)

    # 2. Rasio harga terhadap Moving Average (menangkap tren jangka pendek & menengah)
    for window in [7, 21]:
        ma = data["xauusd"].rolling(window=window).mean()
        feat["xauusd_ma" + str(window) + "_ratio"] = (data["xauusd"] / ma) - 1.0

    # 3. Volatilitas (standar deviasi return emas 7 & 14 hari)
    xau_ret = data["xauusd"].pct_change()
    feat["xauusd_vol7"] = xau_ret.rolling(window=7).std()
    feat["xauusd_vol14"] = xau_ret.rolling(window=14).std()

    # Bersihkan nilai tak hingga jika ada harga yang tetap
    feat = feat.replace([np.inf, -np.inf], np.nan)
    return feat


def prepare_training_data(df: pd.DataFrame):
    """Menyiapkan X (fitur), y (target return hari berikutnya), dan harga penutupan."""
    feat = build_feature_table(df)

    # Target: persentase perubahan XAU/USD besok terhadap hari ini
    feat["target_return"] = df["xauusd"].pct_change().shift(-1)
    feat["target_close"] = df["xauusd"].shift(-1)

    feat = feat.dropna()

    feature_cols = [c for c in feat.columns if c not in ["prev_close", "target_return", "target_close"]]
    X = feat[feature_cols]
    y = feat["target_return"]
    return X, y, feat