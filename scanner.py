import json
from pathlib import Path
import re
import unicodedata
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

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

ETF_PRINCIPALI = {
    "SWDA.MI": "iShares Core MSCI World UCITS ETF",
    "VWCE.MI": "Vanguard FTSE All-World UCITS ETF",
    "CSSPX.MI": "iShares Core S&P 500 UCITS ETF",
    "EIMI.MI": "iShares Core MSCI EM IMI UCITS ETF",
    "EQQQ.MI": "Invesco EQQQ Nasdaq-100 UCITS ETF",
    "SGLD.MI": "Invesco Physical Gold ETC",
    "SPY": "SPDR S&P 500 ETF Trust",
    "QQQ": "Invesco QQQ Trust",
}

FONDI_PREDEFINITI = {
    "FXAIX": "Fidelity 500 Index Fund",
    "VFIAX": "Vanguard 500 Index Fund Admiral",
    "VTSAX": "Vanguard Total Stock Market Index Fund",
}

TITOLI_STATO_ETF = {
    "XEON.MI": "Xtrackers II EUR Overnight Rate Swap UCITS ETF",
    "C3M.MI": "Amundi Euro Government Bond 0-6M UCITS ETF",
    "BTP13.MI": "Amundi Italy BTP Government Bond 1-3Y UCITS ETF",
    "EM710.MI": "iShares Euro Government Bond 7-10yr UCITS ETF",
    "TLT": "iShares 20+ Year Treasury Bond ETF",
    "IEF": "iShares 7-10 Year Treasury Bond ETF",
    "SHY": "iShares 1-3 Year Treasury Bond ETF",
}

TUTTI_NOMI_NOTI = {
    **NOMI_FTSE_MIB,
    **ETF_PRINCIPALI,
    **FONDI_PREDEFINITI,
    **TITOLI_STATO_ETF,
}


def detect_market(ticker: str) -> str:
    """Determina il mercato di riferimento in modo discreto a partire dal ticker."""
    t = ticker.upper().strip()
    if t in ETF_PRINCIPALI:
        return "ETF"
    if t in FONDI_PREDEFINITI:
        return "Fondi"
    if t in TITOLI_STATO_ETF:
        return "Titoli di Stato (ETF)"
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


def classify_summary(prob_target: float, p10_risk: float, match_quality: str) -> str:
    """Restituisce un'etichetta riassuntiva statistica basata su regole esplicite."""
    if match_quality == "Alta" and prob_target >= 30.0 and p10_risk >= -15.0:
        return "Favorevole"
    if match_quality == "Bassa" or prob_target < 15.0 or p10_risk < -20.0:
        return "Cautela"
    return "Da valutare"


def compute_features(df: pd.DataFrame, horizon_days: int = 15) -> pd.DataFrame:
    """Calcola gli indicatori tecnici normalizzati e il rendimento futuro sull'orizzonte scelto."""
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

    h = max(int(horizon_days), 1)
    data["fwd_ret"] = close.shift(-h) / close - 1.0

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
    horizon_days: int = 15,
    target_ret_pct: float = 10.0,
    company_name: str | None = None,
    market_label: str | None = None,
) -> dict | None:
    """Esegue la ricerca dei k analoghi storici su un singolo DataFrame OHLCV."""
    h = max(int(horizon_days), 1)
    min_bars = max(120, h + 60)
    if df is None or df.empty or len(df) < min_bars:
        return None

    feat_df = compute_features(df, horizon_days=h)

    latest_row = feat_df.iloc[[-1]]
    if latest_row[FEATURE_COLS].isna().any(axis=1).iloc[0]:
        return None

    hist_df = feat_df.iloc[:-h].dropna(subset=FEATURE_COLS + ["fwd_ret"])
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
    fwd_returns = neighbors["fwd_ret"].values

    threshold = float(target_ret_pct) / 100.0
    prob_target = float(np.mean(fwd_returns >= threshold) * 100.0)
    mean_ret = float(np.mean(fwd_returns) * 100.0)
    median_ret = float(np.median(fwd_returns) * 100.0)
    p10_risk = float(np.percentile(fwd_returns, 10) * 100.0)
    avg_dist = float(np.mean(distances[0]))
    last_price = float(df["Close"].iloc[-1])

    ret_col_label = f"Rend. {h}gg (%)"
    analog_details = pd.DataFrame(
        {
            "Data": neighbors.index.strftime("%Y-%m-%d"),
            "Distanza": np.round(distances[0], 3),
            ret_col_label: np.round(fwd_returns * 100.0, 2),
        }
    ).sort_values("Distanza")

    resolved_name = company_name or TUTTI_NOMI_NOTI.get(ticker, ticker)
    resolved_market = market_label or detect_market(ticker)
    p10_rounded = round(p10_risk, 2)
    prob_rounded = round(prob_target, 1)
    match_q = classify_match_quality(avg_dist)

    return {
        "Ticker": ticker,
        "Azienda": resolved_name,
        "Mercato": resolved_market,
        "Prezzo": round(last_price, 2),
        "Prob. Target": prob_rounded,
        "Rend. Medio": round(mean_ret, 2),
        "Rend. Mediano": round(median_ret, 2),
        "Rischio P10": p10_rounded,
        "Profilo Rischio": classify_risk_profile(p10_rounded),
        "Dist. Media": round(avg_dist, 3),
        "Qualità Match": match_q,
        "Sintesi": classify_summary(prob_rounded, p10_rounded, match_q),
        "Analoghi": analog_details,
        "ret_col_label": ret_col_label,
    }


def backtest_analog_strategy(
    df: pd.DataFrame,
    k: int = 30,
    horizon_days: int = 15,
    target_ret_pct: float = 10.0,
    min_prob_trigger: float = 25.0,
    max_dist_trigger: float = 2.2,
    step_days: int = 5,
) -> dict | None:
    """Esegue un backtest rolling semplificato sui segnali generati dai k-analoghi."""
    h = max(int(horizon_days), 1)
    if df is None or df.empty or len(df) < max(180, h + 100):
        return None

    feat_df = compute_features(df, horizon_days=h).copy()
    close = feat_df["Close"]
    low = feat_df["Low"]

    realized_ret = close.shift(-h) / close - 1.0
    future_min_low = low.shift(-1).iloc[::-1].rolling(h, min_periods=1).min().iloc[::-1]
    max_dd = (future_min_low / close - 1.0) * 100.0

    feat_df["realized_ret_pct"] = realized_ret * 100.0
    feat_df["max_dd_pct"] = max_dd

    threshold = float(target_ret_pct) / 100.0
    trades = []

    start_idx = 120
    end_idx = len(feat_df) - h - 1

    for idx in range(start_idx, max(start_idx + 1, end_idx), max(int(step_days), 1)):
        row_curr = feat_df.iloc[[idx]]
        if row_curr[FEATURE_COLS].isna().any(axis=1).iloc[0]:
            continue

        cutoff = idx - h
        if cutoff < 100:
            continue

        hist_pool = feat_df.iloc[:cutoff].copy()
        hist_pool["fwd_ret"] = close.shift(-h).iloc[:cutoff] / close.iloc[:cutoff] - 1.0
        hist_pool = hist_pool.dropna(subset=FEATURE_COLS + ["fwd_ret"])

        if len(hist_pool) < max(k + 5, 60):
            continue

        scaler = StandardScaler()
        X_hist = scaler.fit_transform(hist_pool[FEATURE_COLS])
        X_curr = scaler.transform(row_curr[FEATURE_COLS])

        nn = NearestNeighbors(n_neighbors=min(k, len(hist_pool)), metric="euclidean")
        nn.fit(X_hist)
        distances, indices = nn.kneighbors(X_curr)

        avg_dist = float(np.mean(distances[0]))
        fwd_analogs = hist_pool.iloc[indices[0]]["fwd_ret"].values
        prob_sig = float(np.mean(fwd_analogs >= threshold) * 100.0)

        if prob_sig >= min_prob_trigger and avg_dist <= max_dist_trigger:
            r_val = feat_df["realized_ret_pct"].iloc[idx]
            dd_val = feat_df["max_dd_pct"].iloc[idx]
            if pd.notna(r_val):
                trades.append(
                    {
                        "Data Ingresso": feat_df.index[idx].strftime("%Y-%m-%d"),
                        "Prob. Segnale (%)": round(prob_sig, 1),
                        "Dist. Media": round(avg_dist, 3),
                        f"Rend. Reale {h}gg (%)": round(float(r_val), 2),
                        f"Max Drawdown {h}gg (%)": round(float(dd_val), 2) if pd.notna(dd_val) else np.nan,
                        "Target Raggiunto": bool(r_val >= float(target_ret_pct)),
                    }
                )

    if not trades:
        return {
            "Operazioni": 0,
            "Win Rate Target (%)": 0.0,
            "Rend. Medio Reale (%)": 0.0,
            "Rend. Mediano Reale (%)": 0.0,
            "Peggiore Drawdown (%)": 0.0,
            "Storico Operazioni": pd.DataFrame(),
        }

    trades_df = pd.DataFrame(trades)
    ret_col = f"Rend. Reale {h}gg (%)"
    dd_col = f"Max Drawdown {h}gg (%)"

    return {
        "Operazioni": int(len(trades_df)),
        "Win Rate Target (%)": round(float(trades_df["Target Raggiunto"].mean() * 100.0), 1),
        "Rend. Medio Reale (%)": round(float(trades_df[ret_col].mean()), 2),
        "Rend. Mediano Reale (%)": round(float(trades_df[ret_col].median()), 2),
        "Peggiore Drawdown (%)": round(float(trades_df[dd_col].min()), 2),
        "Storico Operazioni": trades_df,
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


# --- RICERCA E MAPPATURA NOME ESTESO -> TICKER ---
_LEGAL_SUFFIXES_RE = re.compile(
    r"\b(s\.?p\.?a\.?|s\.?r\.?l\.?|s\.?a\.?s\.?|n\.?v\.?|s\.?e\.?|a\.?g\.?|inc\.?|corp\.?|co\.?|ltd\.?|plc|etf|ucits)\b",
    re.IGNORECASE,
)


def normalize_ticker_text(text: str) -> str:
    """Normalizza nomi aziendali o ticker rimuovendo accenti, suffissi legali e punteggiatura."""
    normalized = unicodedata.normalize("NFKD", str(text or ""))
    stripped = "".join(ch for ch in normalized if not unicodedata.combining(ch)).lower()
    stripped = _LEGAL_SUFFIXES_RE.sub(" ", stripped)
    stripped = re.sub(r"[^a-z0-9.]+", " ", stripped)
    return re.sub(r"\s+", " ", stripped).strip()


def build_ticker_catalog(
    *sources: dict[str, str],
    custom_aliases_path: str = "custom_tickers.json",
) -> list[tuple[str, str, str]]:
    """Restituisce una lista deduplicata di tuple (ticker, nome_esteso, testo_normalizzato)."""
    catalog: dict[str, str] = {}

    default_sources = sources if sources else (TUTTI_NOMI_NOTI,)
    for src in default_sources:
        if not src:
            continue
        for key, value in src.items():
            k, v = str(key).strip(), str(value).strip()
            if "." in k or (k.isupper() and len(k) <= 6 and " " not in k):
                ticker, name = k.upper(), v
            else:
                ticker, name = v.upper(), k
            if ticker and name:
                catalog.setdefault(ticker, name)

    alias_file = Path(custom_aliases_path)
    if alias_file.exists():
        try:
            extra = json.loads(alias_file.read_text(encoding="utf-8"))
            for name, ticker in extra.items():
                if name and ticker:
                    catalog[str(ticker).strip().upper()] = str(name).strip()
        except Exception:
            pass

    items = [
        (ticker, name, normalize_ticker_text(f"{name} {ticker}"))
        for ticker, name in catalog.items()
    ]
    items.sort(key=lambda x: x[1].lower())
    return items


def search_tickers(
    query: str,
    catalog: list[tuple[str, str, str]],
    limit: int = 25,
) -> list[tuple[str, str]]:
    """Cerca un titolo per nome esteso (anche parziale o disordinato) e restituisce (ticker, nome)."""
    q = normalize_ticker_text(query)
    if not q:
        return [(t, n) for t, n, _ in catalog[:limit]]

    tokens = q.split()
    scored: list[tuple[int, str, str]] = []

    for ticker, name, norm in catalog:
        norm_name = normalize_ticker_text(name)
        if q == norm_name or q == ticker.lower():
            score = 100
        elif norm_name.startswith(q) or ticker.lower().startswith(q):
            score = 80
        elif all(tok in norm for tok in tokens):
            score = 60
        else:
            continue
        scored.append((score, ticker, name))

    scored.sort(key=lambda x: (-x[0], x[2].lower()))
    return [(t, n) for _, t, n in scored[:limit]]


def save_custom_alias(
    name: str,
    ticker: str,
    custom_aliases_path: str = "custom_tickers.json",
) -> None:
    """Salva un alias locale nome -> ticker su file JSON."""
    alias_file = Path(custom_aliases_path)
    data: dict[str, str] = {}
    if alias_file.exists():
        try:
            data = json.loads(alias_file.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data[str(name).strip()] = str(ticker).strip().upper()
    alias_file.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )