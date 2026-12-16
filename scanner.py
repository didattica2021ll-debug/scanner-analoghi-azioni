import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


NOMI_FTSE_MIB = {
    "A2A.MI": "A2A S.p.A.",
    "AMP.MI": "Amplifon S.p.A.",
    "AZM.MI": "Azimut Holding S.p.A.",
    "BAMI.MI": "Banco BPM S.p.A.",
    "BGN.MI": "Banca Generali S.p.A.",
    "BMED.MI": "Banca Mediolanum S.p.A.",
    "BMPS.MI": "Banca Monte dei Paschi di Siena S.p.A.",
    "BPE.MI": "BPER Banca S.p.A.",
    "BZU.MI": "Buzzi S.p.A.",
    "CPR.MI": "Davide Campari-Milano N.V.",
    "DIA.MI": "DiaSorin S.p.A.",
    "ENEL.MI": "Enel S.p.A.",
    "ENI.MI": "Eni S.p.A.",
    "ERG.MI": "ERG S.p.A.",
    "FBK.MI": "FinecoBank Banca Fineco S.p.A.",
    "G.MI": "Assicurazioni Generali S.p.A.",
    "HER.MI": "Hera S.p.A.",
    "IG.MI": "Italgas S.p.A.",
    "INW.MI": "Infrastrutture Wireless Italiane S.p.A.",
    "IP.MI": "Interpump Group S.p.A.",
    "ISP.MI": "Intesa Sanpaolo S.p.A.",
    "IVG.MI": "Iveco Group N.V.",
    "LDO.MI": "Leonardo S.p.A.",
    "MB.MI": "Mediobanca Banca di Credito Finanziario S.p.A.",
    "MONC.MI": "Moncler S.p.A.",
    "NEXI.MI": "Nexi S.p.A.",
    "PIRC.MI": "Pirelli & C. S.p.A.",
    "PRY.MI": "Prysmian S.p.A.",
    "PST.MI": "Poste Italiane S.p.A.",
    "RACE.MI": "Ferrari N.V.",
    "REC.MI": "Recordati Industria Chimica e Farmaceutica S.p.A.",
    "SPM.MI": "Saipem S.p.A.",
    "SRG.MI": "Snam S.p.A.",
    "STLAM.MI": "Stellantis N.V.",
    "STM.MI": "STMicroelectronics N.V.",
    "TEN.MI": "Tenaris S.A.",
    "TIT.MI": "Telecom Italia S.p.A.",
    "TRN.MI": "Terna - Rete Elettrica Nazionale S.p.A.",
    "UCG.MI": "UniCredit S.p.A.",
    "UNI.MI": "Unipol Assicurazioni S.p.A.",
}


def detect_market(ticker: str) -> str:
    """Determina il mercato di riferimento in modo discreto a partire dal ticker."""
    t = ticker.upper().strip()
    if t.endswith(".MI") or t in NOMI_FTSE_MIB:
        return "FTSE MIB"
    if "." not in t:
        return "USA"
    return "Altro / Estero"


def classify_match_quality(avg_dist: float) -> str:
    """Discretizza la distanza euclidea media in fasce di qualità del match."""
    if avg_dist <= 1.8:
        return "Alta"
    if avg_dist <= 2.8:
        return "Media"
    return "Bassa"


def classify_risk_profile(p10_risk: float) -> str:
    """Discretizza il Rischio P10 (%) in fasce di profilo di rischio."""
    if p10_risk >= -8.0:
        return "Basso"
    if p10_risk >= -18.0:
        return "Medio"
    return "Alto"


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcola gli indicatori tecnici normalizzati per il confronto storico."""
    data = df.copy()
    close = data["Close"]
    high = data["High"]
    low = data["Low"]
    volume = data["Volume"]

    data["ret_5"] = close.pct_change(5)
    data["ret_10"] = close.pct_change(10)
    data["ret_20"] = close.pct_change(20)

    sma_20 = close.rolling(20).mean()
    sma_50 = close.rolling(50).mean()
    data["dist_sma20"] = (close - sma_20) / sma_20
    data["dist_sma50"] = (close - sma_50) / sma_50

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    data["rsi_14"] = 100 - (100 / (1 + rs))

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.rolling(14).mean()
    data["atr_pct"] = atr_14 / close

    vol_sma20 = volume.rolling(20).mean()
    data["rel_vol"] = volume / vol_sma20.replace(0, np.nan)

    data["fwd_ret_15"] = close.shift(-15) / close - 1.0

    return data


FEATURE_COLS = [
    "ret_5",
    "ret_10",
    "ret_20",
    "dist_sma20",
    "dist_sma50",
    "rsi_14",
    "atr_pct",
    "rel_vol",
]


def analyze_single_df(
    ticker: str,
    df: pd.DataFrame,
    k: int = 30,
    company_name: str | None = None,
    market_label: str | None = None,
) -> dict | None:
    """Esegue la ricerca dei k analoghi storici su un singolo DataFrame OHLCV."""
    if df is None or df.empty or len(df) < 120:
        return None

    feat_df = compute_features(df)

    latest_row = feat_df.iloc[[-1]]
    if latest_row[FEATURE_COLS].isna().any(axis=1).iloc[0]:
        return None

    hist_df = feat_df.iloc[:-15].dropna(subset=FEATURE_COLS + ["fwd_ret_15"])
    if len(hist_df) < max(k + 5, 60):
        return None

    scaler = StandardScaler()
    X_hist = scaler.fit_transform(hist_df[FEATURE_COLS])
    X_curr = scaler.transform(latest_row[FEATURE_COLS])

    n_neighbors = min(k, len(hist_df))
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
    nn.fit(X_hist)
    distances, indices = nn.kneighbors(X_curr)

    neighbors = hist_df.iloc[indices[0]]
    fwd_returns = neighbors["fwd_ret_15"].values

    prob_10 = float(np.mean(fwd_returns >= 0.10) * 100.0)
    mean_ret = float(np.mean(fwd_returns) * 100.0)
    median_ret = float(np.median(fwd_returns) * 100.0)
    p10_risk = float(np.percentile(fwd_returns, 10) * 100.0)
    avg_dist = float(np.mean(distances[0]))
    last_price = float(df["Close"].iloc[-1])

    analog_details = pd.DataFrame(
        {
            "Data": neighbors.index.strftime("%Y-%m-%d"),
            "Distanza": np.round(distances[0], 3),
            "Rend. 15gg (%)": np.round(fwd_returns * 100.0, 2),
        }
    ).sort_values("Distanza")

    resolved_name = company_name or NOMI_FTSE_MIB.get(ticker, ticker)
    resolved_market = market_label or detect_market(ticker)
    p10_rounded = round(p10_risk, 2)

    return {
        "Ticker": ticker,
        "Azienda": resolved_name,
        "Mercato": resolved_market,
        "Prezzo": round(last_price, 2),
        "Prob. >= +10%": round(prob_10, 1),
        "Rend. Medio 15gg": round(mean_ret, 2),
        "Rend. Mediano 15gg": round(median_ret, 2),
        "Rischio P10": p10_rounded,
        "Profilo Rischio": classify_risk_profile(p10_rounded),
        "Dist. Media": round(avg_dist, 3),
        "Qualità Match": classify_match_quality(avg_dist),
        "Analoghi": analog_details,
    }


def download_batch(tickers: list[str], period: str = "5y") -> dict[str, pd.DataFrame]:
    """Scarica i dati OHLCV per un blocco di ticker gestendo i vari formati MultiIndex di yfinance."""
    if not tickers:
        return {}

    raw = yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        threads=False,
        progress=False,
    )

    result: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return result

    if not isinstance(raw.columns, pd.MultiIndex):
        sub = raw.dropna(how="all")
        if not sub.empty and "Close" in sub.columns:
            sub = sub.copy()
            for col in ["Close", "High", "Low", "Volume"]:
                if col in sub.columns:
                    sub[col] = pd.to_numeric(sub[col], errors="coerce")
            sub = sub.dropna(subset=["Close", "High", "Low", "Volume"])
            if len(sub) >= 120:
                result[tickers[0]] = sub
        return result

    lvl0 = set(raw.columns.get_level_values(0))
    lvl1 = set(raw.columns.get_level_values(1))

    for t in tickers:
        try:
            if t in lvl0:
                sub = raw[t].dropna(how="all")
            elif t in lvl1:
                sub = raw.xs(t, level=1, axis=1).dropna(how="all")
            else:
                continue

            if not sub.empty and "Close" in sub.columns:
                sub = sub.copy()
                for col in ["Close", "High", "Low", "Volume"]:
                    if col in sub.columns:
                        sub[col] = pd.to_numeric(sub[col], errors="coerce")
                sub = sub.dropna(subset=["Close", "High", "Low", "Volume"])
                if len(sub) >= 120:
                    result[t] = sub
        except Exception:
            continue

    return result