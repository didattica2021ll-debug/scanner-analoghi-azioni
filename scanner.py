import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HORIZON_DAYS = 15  # ~3 settimane di borsa
TARGET_RETURN = 0.10  # +10%
K_NEIGHBORS = 30  # analoghi storici da confrontare


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    # Feature normalizzate (adimensionali)
    out["ret_5d"] = close.pct_change(5)
    out["ret_10d"] = close.pct_change(10)
    out["ret_20d"] = close.pct_change(20)
    out["dist_sma20"] = (close / close.rolling(20).mean()) - 1
    out["dist_sma50"] = (close / close.rolling(50).mean()) - 1
    out["rsi_14"] = compute_rsi(close, 14)

    # Volatilita' giornaliera normalizzata
    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    out["atr_pct_14"] = tr.rolling(14).mean() / close

    # Volume relativo alla media a 20 giorni
    out["vol_ratio_20"] = vol / vol.rolling(20).mean().replace(0, np.nan)

    # Target futuro: rendimento a 15 sedute (solo per righe con futuro noto)
    future_ret = close.shift(-HORIZON_DAYS) / close - 1
    out["future_ret_15d"] = future_ret
    out["hit_10pct"] = np.where(
        future_ret.notna(), (future_ret >= TARGET_RETURN).astype(float), np.nan
    )

    return out


def get_ticker_name(ticker: str) -> str:
    """Recupera il nome completo del titolo tramite yfinance."""
    try:
        info = yf.Ticker(ticker).info or {}
        return info.get("longName") or info.get("shortName") or ticker
    except Exception:
        return ticker


def scan_tickers(tickers: list[str], period: str = "5y") -> pd.DataFrame:
    feature_cols = [
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "dist_sma20",
        "dist_sma50",
        "rsi_14",
        "atr_pct_14",
        "vol_ratio_20",
    ]

    historical_rows = []
    latest_snapshots = {}
    histories = {}

    # threads=False evita il blocco SQLite 'database is locked' su Windows
    raw = yf.download(
        tickers,
        period=period,
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    for ticker in tickers:
        try:
            df_t = raw[ticker] if len(tickers) > 1 else raw
            df_t = df_t.dropna(subset=["Close", "High", "Low", "Volume"])
            if len(df_t) < 100:
                continue

            hist_chart = pd.DataFrame(index=df_t.index)
            hist_chart["Close"] = df_t["Close"]
            hist_chart["SMA20"] = df_t["Close"].rolling(20).mean()
            hist_chart["SMA50"] = df_t["Close"].rolling(50).mean()
            histories[ticker] = hist_chart

            feat = build_features(df_t)

            # Dataset storico validato (ha sia feature che esito futuro a 15gg)
            hist_valid = feat.dropna(subset=feature_cols + ["future_ret_15d", "hit_10pct"]).copy()
            hist_valid["ticker"] = ticker
            historical_rows.append(hist_valid)

            # Ultima osservazione disponibile per il segnale odierno
            latest_valid = feat.dropna(subset=feature_cols).tail(1)
            if not latest_valid.empty:
                latest_snapshots[ticker] = latest_valid[feature_cols].iloc[0]
        except Exception:
            continue

    if not historical_rows or not latest_snapshots:
        return pd.DataFrame()

    hist_df = pd.concat(historical_rows)
    scaler = StandardScaler()
    X_hist_scaled = scaler.fit_transform(hist_df[feature_cols])

    nn = NearestNeighbors(n_neighbors=min(K_NEIGHBORS, len(hist_df)), metric="euclidean")
    nn.fit(X_hist_scaled)

    results = []
    for ticker, snap in latest_snapshots.items():
        X_curr_scaled = scaler.transform(snap.to_frame().T)
        distances, indices = nn.kneighbors(X_curr_scaled)
        analogs = hist_df.iloc[indices[0]]
        analog_rets = analogs["future_ret_15d"]
        full_name = get_ticker_name(ticker)

        results.append(
            {
                "ticker": ticker,
                "name": full_name,
                "prob_ge_10pct": analogs["hit_10pct"].mean(),
                "avg_ret_15d": analog_rets.mean(),
                "median_ret_15d": analog_rets.median(),
                "p10_ret_15d": float(np.percentile(analog_rets, 10)),
                "avg_dist": float(np.mean(distances[0])),
                "n_analogs": len(analogs),
                "analog_rets_pct": (analog_rets * 100).tolist(),
                "price_history": histories[ticker],
            }
        )

    out_df = pd.DataFrame(results).sort_values(
        by=["prob_ge_10pct", "median_ret_15d"], ascending=False
    )
    return out_df.reset_index(drop=True)


if __name__ == "__main__":
    watchlist_milano = [
        "ENI.MI", "ENEL.MI", "ISP.MI", "UCG.MI", "RACE.MI", "STLAM.MI",
        "LDO.MI", "PRY.MI", "G.MI", "TEN.MI", "STM.MI", "MONC.MI",
    ]
    watchlist_usa = ["AAPL", "MSFT", "NVDA", "AMD", "AMZN", "META", "TSLA", "JPM"]

    ranking = scan_tickers(watchlist_milano + watchlist_usa, period="5y")
    if ranking.empty:
        print("Nessun dato disponibile.")
    else:
        cols = [
            "ticker", "name", "prob_ge_10pct", "avg_ret_15d",
            "median_ret_15d", "p10_ret_15d", "avg_dist", "n_analogs",
        ]
        display_df = ranking[cols].copy()
        display_df["prob_ge_10pct"] = (display_df["prob_ge_10pct"] * 100).map("{:.1f}%".format)
        display_df["avg_ret_15d"] = (display_df["avg_ret_15d"] * 100).map("{:+.2f}%".format)
        display_df["median_ret_15d"] = (display_df["median_ret_15d"] * 100).map("{:+.2f}%".format)
        display_df["p10_ret_15d"] = (display_df["p10_ret_15d"] * 100).map("{:+.2f}%".format)
        display_df["avg_dist"] = display_df["avg_dist"].map("{:.2f}".format)
        print(display_df.to_string(index=False))