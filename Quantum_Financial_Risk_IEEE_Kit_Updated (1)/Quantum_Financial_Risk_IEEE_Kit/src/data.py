from __future__ import annotations
import io
import requests
import numpy as np
import pandas as pd

BASE = "https://api.hfdatalibrary.com/v1"

def fetch_hf_bars(ticker: str, api_key: str, version: str = "clean") -> pd.DataFrame:
    """Download a ticker's complete 1-minute Parquet history from HF Data Library."""
    ticker = ticker.strip().upper()
    if not ticker or not ticker.replace(".", "").replace("-", "").isalnum():
        raise ValueError("Enter a valid ticker symbol.")
    if not api_key.strip():
        raise ValueError("An HF Data Library API key is required for API downloads.")
    response = requests.get(
        f"{BASE}/bars/{ticker}",
        params={"version": version},
        headers={"X-API-Key": api_key.strip()},
        timeout=180,
    )
    if response.status_code == 401:
        raise ValueError("API key is missing or invalid. Check your HF Data Library account.")
    if response.status_code == 403:
        raise ValueError("Access denied. Verify your email and complete your HF Data Library profile.")
    response.raise_for_status()
    try:
        df = pd.read_parquet(io.BytesIO(response.content))
    except Exception as exc:
        raise ValueError(f"Could not parse the returned Parquet file: {exc}") from exc
    df["ticker"] = ticker
    return df

def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".parquet") or name.endswith(".pq"):
        return pd.read_parquet(uploaded_file)
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    raise ValueError("Upload a CSV or Parquet file.")

def normalize_intraday(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize HF Data Library column names and parse timestamps."""
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    if "datetime" not in out.columns:
        for candidate in ("timestamp", "date_time", "time", "date"):
            if candidate in out.columns:
                out = out.rename(columns={candidate: "datetime"})
                break
    required = {"datetime", "open", "high", "low", "close", "volume"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {', '.join(sorted(missing))}")
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce")
    for c in ("open", "high", "low", "close", "volume"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["datetime", "open", "high", "low", "close"])
    out = out[(out["close"] > 0) & (out["open"] > 0) & (out["high"] > 0) & (out["low"] > 0)]
    out = out.sort_values("datetime").drop_duplicates("datetime")
    return out.reset_index(drop=True)

def intraday_to_daily(intraday: pd.DataFrame) -> pd.DataFrame:
    """Aggregate one-minute OHLCV bars and calculate realized daily variance."""
    x = normalize_intraday(intraday)
    x["session_date"] = x["datetime"].dt.date
    x["minute_log_return"] = x.groupby("session_date")["close"].transform(lambda s: np.log(s).diff())
    daily = x.groupby("session_date", sort=True).agg(
        Open=("open", "first"),
        High=("high", "max"),
        Low=("low", "min"),
        Close=("close", "last"),
        Volume=("volume", "sum"),
        Observed_Minute_Bars=("close", "size"),
        Realized_Variance=("minute_log_return", lambda s: float(np.square(s.dropna()).sum())),
    ).reset_index().rename(columns={"session_date": "Date"})
    daily["Date"] = pd.to_datetime(daily["Date"])
    daily["Realized_Volatility"] = np.sqrt(daily["Realized_Variance"].clip(lower=0)) * np.sqrt(252) * 100
    return daily

def build_research_frame(daily: pd.DataFrame):
    d = daily.copy().sort_values("Date").reset_index(drop=True)
    d["Return"] = np.log(d["Close"] / d["Close"].shift(1))
    d["Range_Pct"] = (d["High"] - d["Low"]) / d["Close"] * 100
    d["Log_Volume_Change"] = np.log1p(d["Volume"]).diff()
    # Realized volatility from 1-minute squared returns; rolling windows use only past/current sessions.
    d["RV_5"] = d["Realized_Variance"].rolling(5).sum().pow(0.5) * np.sqrt(252/5) * 100
    d["RV_10"] = d["Realized_Variance"].rolling(10).sum().pow(0.5) * np.sqrt(252/10) * 100
    d["RV_20"] = d["Realized_Variance"].rolling(20).sum().pow(0.5) * np.sqrt(252/20) * 100
    d["Momentum_5"] = (d["Close"] / d["Close"].shift(5) - 1) * 100
    d["Range_Mean_5"] = d["Range_Pct"].rolling(5).mean()
    # Target: annualized realized volatility over the next five sessions.
    future_rv = d["Realized_Variance"].shift(-1)
    d["Target_RV5"] = np.sqrt(
        future_rv.iloc[::-1].rolling(5).sum().iloc[::-1] * (252/5)
    ) * 100
    feature_cols = ["RV_5", "RV_10", "RV_20", "Momentum_5"]
    model = d.dropna(subset=feature_cols + ["Target_RV5"]).replace([np.inf, -np.inf], np.nan)
    model = model.dropna(subset=feature_cols + ["Target_RV5"]).reset_index(drop=True)
    return d, model, feature_cols
