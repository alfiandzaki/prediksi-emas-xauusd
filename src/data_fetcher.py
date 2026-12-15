import io
import os
import requests
import yfinance as yf
import pandas as pd


def fetch_xauusd_daily(start_date: str = "2021-01-01") -> pd.DataFrame:
    """Mengambil data spot harian XAU/USD dari Stooq CSV, dengan cadangan GC=F."""
    stooq_url = "https://stooq.com/q/d/l/?s=xauusd&i=d"
    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        resp = requests.get(stooq_url, headers=headers, timeout=30)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        if "Date" in df.columns and "Close" in df.columns and len(df) > 100:
            df["date"] = pd.to_datetime(df["Date"]).dt.date
            df = df[df["date"] >= pd.to_datetime(start_date).date()]
            df = df.drop_duplicates(subset=["date"]).sort_values("date")
            df = df.set_index("date")[["Close"]].rename(columns={"Close": "xauusd"})
            df["xauusd"] = df["xauusd"].astype(float)
            print("Sumber XAU/USD: Stooq (Spot XAUUSD)")
            return df
    except Exception as e:
        print(f"Peringatan Stooq gagal ({e}), beralih ke cadangan GC=F...")

    # Cadangan jika Stooq tidak bisa diakses
    raw_gold = yf.download("GC=F", start=start_date, interval="1d", progress=False)["Close"]
    if isinstance(raw_gold, pd.DataFrame):
        raw_gold = raw_gold.iloc[:, 0]
    df_gold = raw_gold.to_frame(name="xauusd")
    df_gold.index = pd.to_datetime(df_gold.index).date
    print("Sumber XAU/USD: Yahoo Finance (GC=F)")
    return df_gold


def fetch_macro_daily(start_date: str = "2021-01-01") -> pd.DataFrame:
    """Mengambil data harian Indeks Dolar, Minyak WTI, dan Batu Bara dari Yahoo Finance."""
    tickers = {
        "dxy": "DX-Y.NYB",
        "oil_wti": "CL=F",
        "coal": "MTF=F",
    }
    raw = yf.download(
        list(tickers.values()),
        start=start_date,
        interval="1d",
        progress=False,
    )["Close"]

    raw = raw.rename(columns={v: k for k, v in tickers.items()})
    raw.index = pd.to_datetime(raw.index).date
    return raw


def build_clean_dataset(save_path: str = "data/dataset_emas_harian.csv") -> pd.DataFrame:
    """Menggabungkan semua variabel berdasarkan tanggal XAU/USD dan menyimpannya ke CSV."""
    df_xau = fetch_xauusd_daily(start_date="2021-01-01")
    df_macro = fetch_macro_daily(start_date="2021-01-01")

    df_merged = df_xau.join(df_macro, how="left")
    df_merged = df_merged.ffill().dropna()
    df_merged.index.name = "date"

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df_merged.to_csv(save_path)
    return df_merged


if __name__ == "__main__":
    print("Sedang menarik dan menggabungkan data...")
    df = build_clean_dataset()
    print(f"Berhasil! Total baris data bersih: {len(df)}")
    print("\n5 data paling awal:")
    print(df.head())
    print("\n5 data paling baru:")
    print(df.tail())