import json
import os
import numpy as np
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from xgboost import XGBRegressor

from src.data_fetcher import build_clean_dataset
from src.features import prepare_training_data


def train_and_evaluate():
    print("1. Memperbarui dataset terbaru...")
    df = build_clean_dataset("data/dataset_emas_harian.csv")

    print("2. Menyusun fitur...")
    X, y, full_feat = prepare_training_data(df)

    # Pembagian kronologis 80% train, 20% test (tidak diacak!)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"3. Melatih XGBoost ({len(X_train)} data latih, {len(X_test)} data uji)...")
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_train, y_train)

    # Konversi prediksi return kembali ke harga USD pada data uji
    pred_return = model.predict(X_test)
    prev_close_test = full_feat["prev_close"].iloc[split_idx:]
    actual_close_test = full_feat["target_close"].iloc[split_idx:]
    pred_close_test = prev_close_test * (1.0 + pred_return)

    rmse = float(np.sqrt(mean_squared_error(actual_close_test, pred_close_test)))
    mae = float(mean_absolute_error(actual_close_test, pred_close_test))
    mape = float(mean_absolute_percentage_error(actual_close_test, pred_close_test) * 100)

    # Naive baseline: memprediksi harga besok sama dengan harga hari ini
    naive_rmse = float(np.sqrt(mean_squared_error(actual_close_test, prev_close_test)))

    print("\n--- Hasil Evaluasi pada Data Uji Terbaru ---")
    print(f"RMSE XGBoost   : USD {rmse:.2f}")
    print(f"RMSE Baseline  : USD {naive_rmse:.2f}")
    print(f"MAE XGBoost    : USD {mae:.2f}")
    print(f"MAPE XGBoost   : {mape:.2f}%")

    os.makedirs("models", exist_ok=True)
    model.save_model("models/model_emas.json")

    metrics = {
        "last_trained": datetime.now().strftime("%Y-%m-%d %H:%M WIB"),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "latest_data_date": str(df.index[-1]),
        "rmse_usd": round(rmse, 2),
        "naive_rmse_usd": round(naive_rmse, 2),
        "mae_usd": round(mae, 2),
        "mape_percent": round(mape, 2),
        "feature_columns": list(X.columns),
    }
    with open("models/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nModel dan metrik berhasil disimpan di folder models/!")


if __name__ == "__main__":
    train_and_evaluate()