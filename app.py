from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import io
import json
import re
import secrets
import string
from urllib.parse import quote

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
from scanner import (
    ETF_PRINCIPALI,
    NOMI_FTSE_MIB,
    TUTTI_NOMI_NOTI,
    analyze_single_df,
    classify_match_quality,
    classify_risk_profile,
    classify_summary,
    detect_market,
    download_batch,
)

st.set_page_config(
    page_title="Scanner Mercati",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stExpander"] details summary {
        font-weight: 600;
    }
    .stButton > button {
        margin-top: 0.15rem;
    }
    [data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 12px 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FTSE_MIB_TICKERS = sorted(list(NOMI_FTSE_MIB.keys()))

CAC40_BASE: dict[str, str] = {
    "AC.PA": "Accor",
    "ACA.PA": "Crédit Agricole",
    "AI.PA": "Air Liquide",
    "AIR.PA": "Airbus",
    "ALO.PA": "Alstom",
    "BN.PA": "Danone",
    "BNP.PA": "BNP Paribas",
    "CA.PA": "Carrefour",
    "CAP.PA": "Capgemini",
    "CS.PA": "AXA",
    "DG.PA": "Vinci",
    "DSY.PA": "Dassault Systèmes",
    "EDEN.PA": "Edenred",
    "EL.PA": "EssilorLuxottica",
    "EN.PA": "Bouygues",
    "ENGI.PA": "Engie",
    "ERF.PA": "Eurofins Scientific",
    "GLE.PA": "Société Générale",
    "HO.PA": "Thales",
    "KER.PA": "Kering",
    "LR.PA": "Legrand",
    "MC.PA": "LVMH",
    "ML.PA": "Michelin",
    "MT.AS": "ArcelorMittal",
    "OR.PA": "L'Oréal",
    "ORA.PA": "Orange",
    "PUB.PA": "Publicis Groupe",
    "RI.PA": "Pernod Ricard",
    "RMS.PA": "Hermès",
    "RNO.PA": "Renault",
    "SAF.PA": "Safran",
    "SAN.PA": "Sanofi",
    "SGO.PA": "Saint-Gobain",
    "STMPA.PA": "STMicroelectronics",
    "SU.PA": "Schneider Electric",
    "TTE.PA": "TotalEnergies",
    "URW.AS": "Unibail-Rodamco-Westfield",
    "VIE.PA": "Veolia",
    "VIV.PA": "Vivendi",
    "WLN.PA": "Worldline",
}

PRICE_RANGE_MAP = {
    "6 mesi": "6mo",
    "1 anno": "1y",
    "2 anni": "2y",
    "5 anni": "5y",
}

FV_COLUMN_SPECS: list[tuple[str, str, str]] = [
    (
        "Ticker",
        "Ticker",
        "Simbolo univoco del titolo sul mercato di quotazione (es. INTC, UCG.MI, MC.PA).",
    ),
    (
        "Settore",
        "Settore",
        "Comparto industriale o merceologico di appartenenza (es. Technology, Financial Services). Serve per calcolare le mediane di riferimento.",
    ),
    (
        "Mercato",
        "Mercato",
        "Listino o paniere di riferimento del titolo (es. FTSE MIB, CAC 40, S&P 500, ETF).",
    ),
    (
        "Valutazione",
        "Valutazione",
        "Giudizio sintetico basato su Scost. FV: Sottovalutata (≤ -15%), In linea (-15%..+15%), Sopravvalutata (≥ +15%), oppure N/D se mancano multipli.",
    ),
    (
        "Fair Value",
        "Fair Value",
        "Prezzo teorico stimato come mediana tra multipli normalizzati sul settore (P/E e P/B) e target di consenso (quando disponibile).",
    ),
    (
        "Scost. FV (%)",
        "Scost. FV",
        "Distanza percentuale del prezzo attuale rispetto al Fair Value: ((Prezzo / Fair Value) - 1) × 100. Valori negativi indicano potenziale sconto.",
    ),
    (
        "P/E",
        "P/E",
        "Price/Earnings (prezzo / utili): indica quanti anni di utili correnti (o stimati, se trailing non disponibile) corrispondono al prezzo attuale.",
    ),
    (
        "P/E Settore",
        "P/E Sett.",
        "Mediana del P/E calcolata sull'indice di appartenenza (FTSE MIB, CAC 40, S&P 500 quando attivo).",
    ),
    (
        "P/B",
        "P/B",
        "Price/Book (prezzo / patrimonio netto contabile per azione): misura il multiplo sul valore contabile, utile soprattutto per banche e società patrimoniali.",
    ),
    (
        "P/B Settore",
        "P/B Sett.",
        "Mediana del P/B calcolata sull'indice di appartenenza (FTSE MIB, CAC 40, S&P 500 quando attivo).",
    ),
]


def parse_tickers(raw_text: str) -> list[str]:
    tokens = re.split(r"[,;\s\n\r]+", str(raw_text or "").upper().strip())
    seen = set()
    clean = []
    for tok in tokens:
        if tok and tok not in seen:
            seen.add(tok)
            clean.append(tok)
    return clean


def compute_regime_metrics(tickers_tuple: tuple[str, ...]) -> dict[str, dict]:
    """Calcola metriche di contesto breve (Rend. 5gg, Dist. SMA20, DD 60gg, striscia ribassista, shock vola)."""
    tickers = tuple(sorted({str(t).strip().upper() for t in tickers_tuple if str(t).strip()}))
    out: dict[str, dict] = {}
    if not tickers:
        return out

    try:
        df = yf.download(
            tickers=list(tickers),
            period="6mo",
            interval="1d",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
    except Exception:
        df = pd.DataFrame()

    def _extract_close(sym: str) -> pd.Series:
        if df is None or df.empty:
            return pd.Series(dtype=float)
        if isinstance(df.columns, pd.MultiIndex):
            lvl0 = set(df.columns.get_level_values(0))
            if "Close" in lvl0:
                c = df["Close"]
                if isinstance(c, pd.DataFrame) and sym in c.columns:
                    return pd.to_numeric(c[sym], errors="coerce").dropna()
            if sym in lvl0 and "Close" in df[sym].columns:
                return pd.to_numeric(df[sym]["Close"], errors="coerce").dropna()
            return pd.Series(dtype=float)
        if "Close" in df.columns and len(tickers) == 1:
            return pd.to_numeric(df["Close"], errors="coerce").dropna()
        return pd.Series(dtype=float)

    for sym in tickers:
        s = _extract_close(sym)
        if len(s) < 25:
            out[sym] = {
                "Rend. 5gg (%)": np.nan,
                "Dist. SMA20 (%)": np.nan,
                "DD 60gg (%)": np.nan,
                "Striscia neg.": 0,
                "Shock vola": np.nan,
                "Regime": "Normale",
            }
            continue

        arr = s.to_numpy(dtype=float)
        last = arr[-1]
        ret_5d = ((last / arr[-6]) - 1.0) * 100.0 if len(arr) >= 6 and arr[-6] else np.nan
        sma20 = float(np.mean(arr[-20:]))
        dist_sma20 = ((last / sma20) - 1.0) * 100.0 if sma20 else np.nan
        win60 = arr[-60:] if len(arr) >= 60 else arr
        max60 = float(np.max(win60))
        dd_60d = ((last / max60) - 1.0) * 100.0 if max60 else np.nan

        rets = np.diff(arr) / arr[:-1]
        neg_streak = 0
        for r in reversed(rets):
            if r < 0:
                neg_streak += 1
            else:
                break

        vol_5 = float(np.std(rets[-5:])) if len(rets) >= 5 else np.nan
        vol_60 = float(np.std(rets[-60:])) if len(rets) >= 60 else np.nan
        vol_ratio = (vol_5 / vol_60) if (vol_5 and vol_60 and vol_60 > 0) else np.nan

        is_freefall = (
            (pd.notna(ret_5d) and ret_5d <= -20.0)
            or (neg_streak >= 4 and pd.notna(ret_5d) and ret_5d <= -15.0)
        )
        is_countertrend = (
            (pd.notna(ret_5d) and ret_5d <= -12.0)
            or (neg_streak >= 3 and pd.notna(ret_5d) and ret_5d <= -8.0)
            or (pd.notna(dd_60d) and pd.notna(vol_ratio) and dd_60d <= -20.0 and vol_ratio >= 1.5)
        )

        if is_freefall:
            regime = "Caduta libera"
        elif is_countertrend:
            regime = "Controtendenza"
        else:
            regime = "Normale"

        out[sym] = {
            "Rend. 5gg (%)": round(float(ret_5d), 2) if pd.notna(ret_5d) else np.nan,
            "Dist. SMA20 (%)": round(float(dist_sma20), 2) if pd.notna(dist_sma20) else np.nan,
            "DD 60gg (%)": round(float(dd_60d), 2) if pd.notna(dd_60d) else np.nan,
            "Striscia neg.": int(neg_streak),
            "Shock vola": round(float(vol_ratio), 2) if pd.notna(vol_ratio) else np.nan,
            "Regime": regime,
        }
    return out


def enrich_with_regime_guard(df_res: pd.DataFrame, downgrade_summary: bool = True) -> pd.DataFrame:
    """Arricchisce df_res con metriche di contesto breve e guardia anti-caduta senza alterare i calcoli kNN."""
    out = df_res.copy()
    tickers = tuple(out["Ticker"].astype(str).str.upper().unique().tolist())
    metrics_map = compute_regime_metrics(tickers)

    r5, d20, dd60, streak, shock, regimes, sintesi_adj = [], [], [], [], [], [], []
    for _, row in out.iterrows():
        t = str(row["Ticker"]).upper()
        m = metrics_map.get(t, {})
        reg = str(m.get("Regime", "Normale"))
        r5.append(m.get("Rend. 5gg (%)", np.nan))
        d20.append(m.get("Dist. SMA20 (%)", np.nan))
        dd60.append(m.get("DD 60gg (%)", np.nan))
        streak.append(int(m.get("Striscia neg.", 0)))
        shock.append(m.get("Shock vola", np.nan))
        regimes.append(reg)

        s_val = str(row.get("Sintesi", "Da valutare"))
        if downgrade_summary and s_val == "Favorevole" and reg in ("Controtendenza", "Caduta libera"):
            s_val = "Da valutare"
        sintesi_adj.append(s_val)

    out["Rend. 5gg (%)"] = r5
    out["Dist. SMA20 (%)"] = d20
    out["DD 60gg (%)"] = dd60
    out["Striscia neg."] = streak
    out["Shock vola"] = shock
    out["Regime"] = regimes
    out["Sintesi"] = sintesi_adj
    return out


# --- SYNC CLOUD (GOOGLE APPS SCRIPT + NOME/ID PORTAFOGLIO) ---
def _sync_url() -> str:
    try:
        return str(st.secrets.get("PORTFOLIO_SYNC_URL", "")).strip()
    except Exception:
        return ""


def _sync_token() -> str:
    try:
        return str(st.secrets.get("PORTFOLIO_SYNC_TOKEN", "")).strip()
    except Exception:
        return ""


def generate_portfolio_id(length: int = 10) -> str:
    alphabet = string.ascii_uppercase + string.digits
    code = "".join(secrets.choice(alphabet) for _ in range(length))
    return f"PF-{code}"


def normalize_portfolio_id(raw_id: str) -> str:
    clean = re.sub(r"[^A-Z0-9_-]", "", str(raw_id or "").strip().upper())
    return clean[:32]


def load_portfolio_from_cloud(portfolio_id: str) -> tuple[bool, list[str], str]:
    url = _sync_url()
    pid = normalize_portfolio_id(portfolio_id)
    if not url:
        return False, [], "PORTFOLIO_SYNC_URL non configurato nei Secrets."
    if not pid:
        return False, [], "Nome portafoglio mancante o non valido."
    try:
        resp = requests.get(
            url,
            params={"id": pid, "token": _sync_token()},
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            return False, [], str(data.get("error", "Errore lettura cloud."))
        tickers = parse_tickers(" ".join(data.get("tickers", [])))
        return True, tickers, str(data.get("updated_at", ""))
    except Exception as exc:
        return False, [], str(exc)


def save_portfolio_to_cloud(portfolio_id: str, tickers: list[str]) -> tuple[bool, str]:
    url = _sync_url()
    pid = normalize_portfolio_id(portfolio_id)
    if not url:
        return False, "PORTFOLIO_SYNC_URL non configurato nei Secrets."
    if not pid:
        return False, "Nome portafoglio mancante o non valido."
    try:
        resp = requests.post(
            url,
            json={
                "id": pid,
                "tickers": sorted({str(t).strip().upper() for t in tickers if str(t).strip()}),
                "token": _sync_token(),
            },
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            return False, str(data.get("error", "Errore salvataggio cloud."))
        return True, str(data.get("updated_at", ""))
    except Exception as exc:
        return False, str(exc)


def _sync_query_params(tickers: list[str] | None = None, portfolio_id: str | None = None) -> None:
    clean_tickers = (
        sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
        if tickers is not None
        else get_sell_watchlist()
    )
    pid = (
        normalize_portfolio_id(portfolio_id)
        if portfolio_id is not None
        else normalize_portfolio_id(st.session_state.get("portfolio_id", ""))
    )

    if pid:
        st.query_params["id"] = pid
    else:
        st.query_params.pop("id", None)

    if clean_tickers:
        st.query_params["sell"] = ",".join(clean_tickers)
    else:
        st.query_params.pop("sell", None)


# --- GESTIONE PORTAFOGLIO (SESSIONE + NOME CLOUD + QUERY PARAMS) ---
def get_portfolio_id() -> str:
    if "portfolio_id" not in st.session_state:
        qp_id = normalize_portfolio_id(st.query_params.get("id", ""))
        st.session_state["portfolio_id"] = qp_id
    return normalize_portfolio_id(st.session_state.get("portfolio_id", ""))


def set_portfolio_id(
    portfolio_id: str,
    sync_url: bool = True,
    update_input_key: bool = False,
) -> str:
    pid = normalize_portfolio_id(portfolio_id)
    st.session_state["portfolio_id"] = pid
    if update_input_key:
        st.session_state["sell_id_input"] = pid
    if sync_url:
        _sync_query_params(portfolio_id=pid)
    return pid


def get_sell_watchlist() -> list[str]:
    if "sell_watchlist" not in st.session_state:
        qp = st.query_params.get("sell", "")
        st.session_state["sell_watchlist"] = parse_tickers(qp) if qp else []
    raw = st.session_state.get("sell_watchlist", [])
    clean = sorted({str(t).strip().upper() for t in raw if str(t).strip()})
    st.session_state["sell_watchlist"] = clean
    return clean


def set_sell_watchlist(tickers: list[str], sync_url: bool = True) -> None:
    clean = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
    st.session_state["sell_watchlist"] = clean
    if sync_url:
        _sync_query_params(tickers=clean)


def clear_portfolio_checkbox_keys(ticker: str) -> None:
    t = str(ticker).strip().upper()
    suffix = f"_in_portfolio_{t}"
    keys_to_del = [
        k
        for k in st.session_state.keys()
        if str(k).endswith(suffix) or str(k).endswith("_last_ticker")
    ]
    for k in keys_to_del:
        del st.session_state[k]


def add_to_sell_watchlist(ticker: str) -> None:
    s = set(get_sell_watchlist())
    t = str(ticker).strip().upper()
    if t:
        s.add(t)
        set_sell_watchlist(list(s))


def remove_from_sell_watchlist(ticker: str) -> None:
    s = set(get_sell_watchlist())
    t = str(ticker).strip().upper()
    s.discard(t)
    set_sell_watchlist(list(s))
    clear_portfolio_checkbox_keys(t)


def clear_all_sell_watchlist() -> None:
    current = get_sell_watchlist()
    set_sell_watchlist([])
    for t in current:
        clear_portfolio_checkbox_keys(t)


def _toggle_portfolio_ticker(ticker: str, cb_key: str) -> None:
    checked = bool(st.session_state.get(cb_key, False))
    if checked:
        add_to_sell_watchlist(ticker)
    else:
        remove_from_sell_watchlist(ticker)


# Bootstrap iniziale: nome/ID da query param + autoload cloud una sola volta per ID
_init_pid = get_portfolio_id()
_init_list = get_sell_watchlist()

if _init_pid and _sync_url() and st.session_state.get("_cloud_loaded_id") != _init_pid:
    st.session_state["_cloud_loaded_id"] = _init_pid
    ok_load, cloud_tickers, cloud_updated = load_portfolio_from_cloud(_init_pid)
    if ok_load:
        st.session_state["_cloud_saved_watchlist"] = list(cloud_tickers)
        if cloud_tickers:
            set_sell_watchlist(cloud_tickers, sync_url=False)
            st.session_state["cloud_status_msg"] = (
                f"Caricato {_init_pid} dal cloud ({len(cloud_tickers)} posizioni"
                + (f", agg. {cloud_updated}" if cloud_updated else "")
                + ")."
            )
        elif not _init_list:
            st.session_state["cloud_status_msg"] = f"{_init_pid} collegato (nessuna posizione salvata)."
        _sync_query_params(portfolio_id=_init_pid)
    else:
        st.session_state["cloud_error_msg"] = f"Autoload cloud fallito per {_init_pid}: {cloud_updated}"


@st.cache_data(ttl=86400, show_spinner=False)
def get_sp500_names_and_tickers() -> dict[str, str]:
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        df = tables[0]
        mapping: dict[str, str] = {}
        for _, row in df.iterrows():
            sym = str(row.get("Symbol", "")).replace(".", "-").strip().upper()
            sec = str(row.get("Security", "")).strip()
            if sym and sym != "NAN":
                mapping[sym] = sec if sec and sec != "NAN" else sym
        return mapping
    except Exception:
        return {}


@st.cache_data(ttl=86400, show_spinner=False)
def get_sp500_tickers() -> list[str]:
    mapping = get_sp500_names_and_tickers()
    if len(mapping) > 50:
        return sorted(list(mapping.keys()))
    st.warning("S&P 500 da Wikipedia non disponibile; uso lista USA di fallback.")
    return ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA"]


@st.cache_data(ttl=86400, show_spinner=False)
def get_cac40_names_and_tickers() -> dict[str, str]:
    try:
        url = "https://en.wikipedia.org/wiki/CAC_40"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        for tbl in tables:
            cols = [str(c).strip() for c in tbl.columns]
            col_ticker = next((c for c in cols if "Ticker" in c or "Symbol" in c), None)
            col_name = next((c for c in cols if "Company" in c or "Name" in c), None)
            if col_ticker:
                mapping: dict[str, str] = {}
                for _, row in tbl.iterrows():
                    raw_sym = str(row.get(col_ticker, "")).strip().upper()
                    if not raw_sym or raw_sym == "NAN":
                        continue
                    sym = raw_sym if "." in raw_sym else f"{raw_sym}.PA"
                    comp = str(row.get(col_name, "")).strip() if col_name else sym
                    mapping[sym] = comp if comp and comp != "NAN" else sym
                if len(mapping) >= 20:
                    return mapping
    except Exception:
        pass
    return dict(CAC40_BASE)


@st.cache_data(ttl=86400, show_spinner=False)
def get_cac40_tickers() -> list[str]:
    mapping = get_cac40_names_and_tickers()
    return sorted(list(mapping.keys())) if mapping else sorted(list(CAC40_BASE.keys()))


@st.cache_data(ttl=86400, show_spinner=False)
def resolve_company_names(tickers_tuple: tuple[str, ...]) -> dict[str, str]:
    known_names: dict[str, str] = {}
    known_names.update(TUTTI_NOMI_NOTI)
    known_names.update(CAC40_BASE)
    known_names.update(get_cac40_names_and_tickers())
    known_names.update(get_sp500_names_and_tickers())

    resolved: dict[str, str] = {}
    missing: list[str] = []
    for t in tickers_tuple:
        if t in known_names and known_names[t] != t:
            resolved[t] = known_names[t]
        else:
            missing.append(t)

    for t in missing:
        try:
            info = yf.Ticker(t).info or {}
            name = info.get("longName") or info.get("shortName") or t
            resolved[t] = str(name).strip()
        except Exception:
            resolved[t] = t
    return resolved


@st.cache_data(ttl=86400, show_spinner=False)
def resolve_markets(tickers_tuple: tuple[str, ...], default_category: str) -> dict[str, str]:
    sp500 = set(get_sp500_names_and_tickers().keys())
    cac40 = set(get_cac40_names_and_tickers().keys()) | set(CAC40_BASE.keys())

    market_map: dict[str, str] = {}
    for t in tickers_tuple:
        tu = t.upper().strip()
        if tu in ETF_PRINCIPALI:
            market_map[t] = "ETF"
        elif tu.endswith(".MI") or tu in NOMI_FTSE_MIB:
            market_map[t] = "FTSE MIB"
        elif tu.endswith(".PA") or tu in cac40:
            market_map[t] = "CAC 40"
        elif tu in sp500:
            market_map[t] = "S&P 500"
        elif "." not in tu:
            market_map[t] = "USA"
        else:
            market_map[t] = default_category or detect_market(tu)
    return market_map


def _safe_pos_float(val) -> float | None:
    try:
        x = float(val)
        if np.isfinite(x) and x > 0:
            return x
    except Exception:
        pass
    return None


@st.cache_data(ttl=10800, show_spinner=False)
def fetch_valuation_snapshot(tickers_tuple: tuple[str, ...]) -> dict[str, dict]:
    tickers = tuple(sorted({str(t).strip().upper() for t in tickers_tuple if str(t).strip()}))
    out: dict[str, dict] = {}

    def _fetch_one(sym: str) -> tuple[str, dict]:
        try:
            info = yf.Ticker(sym).info or {}
            quote_type = str(info.get("quoteType") or "").strip().upper()
            sector = str(info.get("sector") or info.get("quoteType") or "N/D").strip()
            pe = _safe_pos_float(info.get("trailingPE"))
            fwd_pe = _safe_pos_float(info.get("forwardPE"))
            pb = _safe_pos_float(info.get("priceToBook"))
            target_mean = _safe_pos_float(info.get("targetMeanPrice"))
            eps = _safe_pos_float(info.get("trailingEps"))
            bvps = _safe_pos_float(info.get("bookValue"))
            return sym, {
                "QuoteType": quote_type,
                "Settore": sector if sector else "N/D",
                "PE": pe if pe is not None else fwd_pe,
                "PB": pb,
                "TargetPrice": target_mean,
                "EPS": eps,
                "BVPS": bvps,
            }
        except Exception:
            return sym, {
                "QuoteType": "",
                "Settore": "N/D",
                "PE": None,
                "PB": None,
                "TargetPrice": None,
                "EPS": None,
                "BVPS": None,
            }

    max_workers = min(8, max(1, len(tickers)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_one, t) for t in tickers]
        for fut in as_completed(futures):
            sym, payload = fut.result()
            out[sym] = payload
    return out


def _index_medians_by_sector(index_tickers: tuple[str, ...]) -> tuple[dict[str, float], dict[str, float]]:
    snap = fetch_valuation_snapshot(index_tickers)
    rows = []
    for sym, info in snap.items():
        if str(info.get("QuoteType", "")).upper() == "ETF":
            continue
        rows.append({
            "Settore": info.get("Settore", "N/D"),
            "PE": info.get("PE"),
            "PB": info.get("PB"),
        })
    if not rows:
        return {}, {}
    df_idx = pd.DataFrame(rows)
    pe_med = pd.to_numeric(df_idx["PE"], errors="coerce").groupby(df_idx["Settore"]).median().dropna().to_dict()
    pb_med = pd.to_numeric(df_idx["PB"], errors="coerce").groupby(df_idx["Settore"]).median().dropna().to_dict()
    return pe_med, pb_med


def enrich_with_fair_value(df_res: pd.DataFrame, include_sp500_benchmark: bool = True) -> pd.DataFrame:
    out = df_res.copy()
    tickers = tuple(out["Ticker"].astype(str).str.upper().unique().tolist())
    snap = fetch_valuation_snapshot(tickers)

    sectors, pe_vals, pb_vals, target_vals, eps_vals, bvps_vals, qtypes = [], [], [], [], [], [], []
    for _, row in out.iterrows():
        t = str(row["Ticker"]).upper()
        info = snap.get(t, {})
        qtypes.append(str(info.get("QuoteType", "")).upper())
        sectors.append(info.get("Settore", "N/D"))
        pe_vals.append(info.get("PE"))
        pb_vals.append(info.get("PB"))
        target_vals.append(info.get("TargetPrice"))
        eps_vals.append(info.get("EPS"))
        bvps_vals.append(info.get("BVPS"))

    out["_QuoteType"] = qtypes
    out["Settore"] = sectors
    out["P/E"] = pe_vals
    out["P/B"] = pb_vals
    out["_TargetPrice"] = target_vals
    out["_EPS"] = eps_vals
    out["_BVPS"] = bvps_vals

    non_etf_mask = (out["_QuoteType"] != "ETF") & (out["Mercato"] != "ETF")
    pe_series = pd.to_numeric(out["P/E"], errors="coerce")
    pb_series = pd.to_numeric(out["P/B"], errors="coerce")
    local_pe_med = pe_series.where(non_etf_mask).groupby(out["Settore"]).transform("median")
    local_pb_med = pb_series.where(non_etf_mask).groupby(out["Settore"]).transform("median")

    needed_markets = set(out.loc[non_etf_mask, "Mercato"].astype(str).unique().tolist())
    benchmark_maps: dict[str, tuple[dict[str, float], dict[str, float]]] = {}
    if "FTSE MIB" in needed_markets:
        benchmark_maps["FTSE MIB"] = _index_medians_by_sector(tuple(FTSE_MIB_TICKERS))
    if "CAC 40" in needed_markets:
        benchmark_maps["CAC 40"] = _index_medians_by_sector(tuple(get_cac40_tickers()))
    if include_sp500_benchmark and "S&P 500" in needed_markets:
        benchmark_maps["S&P 500"] = _index_medians_by_sector(tuple(get_sp500_tickers()))

    pe_sec_out, pb_sec_out = [], []
    for idx, row in out.iterrows():
        if not bool(non_etf_mask.iloc[idx]):
            pe_sec_out.append(np.nan)
            pb_sec_out.append(np.nan)
            continue
        mkt = str(row.get("Mercato", ""))
        sec = str(row.get("Settore", "N/D"))
        pe_val = local_pe_med.iloc[idx]
        pb_val = local_pb_med.iloc[idx]
        if mkt in benchmark_maps:
            b_pe, b_pb = benchmark_maps[mkt]
            if sec in b_pe:
                pe_val = b_pe[sec]
            if sec in b_pb:
                pb_val = b_pb[sec]
        pe_sec_out.append(pe_val)
        pb_sec_out.append(pb_val)

    out["P/E Settore"] = pe_sec_out
    out["P/B Settore"] = pb_sec_out

    fair_values, val_diffs_pct, val_labels = [], [], []
    for idx, row in out.iterrows():
        if not bool(non_etf_mask.iloc[idx]):
            fair_values.append(np.nan)
            val_diffs_pct.append(np.nan)
            val_labels.append("N/D")
            continue
        price = _safe_pos_float(row.get("Prezzo"))
        pe = _safe_pos_float(row.get("P/E"))
        pb = _safe_pos_float(row.get("P/B"))
        pe_sec = _safe_pos_float(row.get("P/E Settore"))
        pb_sec = _safe_pos_float(row.get("P/B Settore"))
        target_p = _safe_pos_float(row.get("_TargetPrice"))
        eps = _safe_pos_float(row.get("_EPS"))
        bvps = _safe_pos_float(row.get("_BVPS"))

        estimates = []
        if eps is not None and pe_sec is not None:
            estimates.append(eps * pe_sec)
        elif price is not None and pe is not None and pe_sec is not None:
            estimates.append(price * (pe_sec / pe))
        if bvps is not None and pb_sec is not None:
            estimates.append(bvps * pb_sec)
        elif price is not None and pb is not None and pb_sec is not None:
            estimates.append(price * (pb_sec / pb))
        if target_p is not None:
            estimates.append(target_p)

        if price is not None and estimates:
            fv = float(np.median(estimates))
            diff_pct = ((price / fv) - 1.0) * 100.0
            if diff_pct <= -15.0:
                label = "Sottovalutata"
            elif diff_pct >= 15.0:
                label = "Sopravvalutata"
            else:
                label = "In linea"
            fair_values.append(round(fv, 2))
            val_diffs_pct.append(round(diff_pct, 2))
            val_labels.append(label)
        else:
            fair_values.append(np.nan)
            val_diffs_pct.append(np.nan)
            val_labels.append("N/D")

    out["Fair Value"] = fair_values
    out["Scost. FV (%)"] = val_diffs_pct
    out["Valutazione"] = val_labels
    return out.drop(columns=["_QuoteType", "_TargetPrice", "_EPS", "_BVPS"])


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_price_history(ticker: str, period: str) -> pd.DataFrame:
    try:
        df = yf.download(tickers=ticker, period=period, interval="1d", auto_adjust=True, threads=False, progress=False)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            lvl0 = set(df.columns.get_level_values(0))
            if "Close" in lvl0:
                close_s = df["Close"]
                if isinstance(close_s, pd.DataFrame):
                    close_s = close_s.iloc[:, 0]
            elif ticker in lvl0 and "Close" in df[ticker].columns:
                close_s = df[ticker]["Close"]
            else:
                return pd.DataFrame()
        else:
            if "Close" not in df.columns:
                return pd.DataFrame()
            close_s = df["Close"]
        s = pd.to_numeric(close_s, errors="coerce").dropna()
        if s.empty:
            return pd.DataFrame()
        idx = pd.to_datetime(s.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        return pd.DataFrame({"Data": idx, "Close": s.to_numpy(dtype=float)})
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_seasonal_history(ticker: str, period: str = "10y") -> pd.DataFrame:
    return fetch_price_history(ticker, period)


def build_seasonal_window_table(price_df: pd.DataFrame, window_days: int = 15, ref_date: pd.Timestamp | None = None) -> pd.DataFrame:
    if price_df is None or price_df.empty:
        return pd.DataFrame()
    df = price_df.sort_values("Data").drop_duplicates(subset=["Data"]).reset_index(drop=True)
    dates = pd.to_datetime(df["Data"])
    closes = df["Close"].to_numpy(dtype=float)
    today = pd.Timestamp.today().normalize() if ref_date is None else pd.Timestamp(ref_date).normalize()
    years = sorted(set(dates.dt.year.tolist()))
    rows = []
    for yr in years:
        if yr >= today.year:
            continue
        try:
            center = today.replace(year=yr)
        except ValueError:
            center = pd.Timestamp(year=yr, month=2, day=28)
        diffs = (dates - center).abs()
        pos = int(diffs.idxmin())
        if diffs.iloc[pos] > pd.Timedelta(days=10):
            continue
        i_start = max(0, pos - window_days)
        i_end = min(len(closes) - 1, pos + window_days)
        if (pos - i_start) < 3 or (i_end - pos) < 3:
            continue
        p_center, p_start, p_end = closes[pos], closes[i_start], closes[i_end]
        sub = closes[i_start : i_end + 1]
        rows.append({
            "Anno": yr,
            "Data rif.": dates.iloc[pos].strftime("%Y-%m-%d"),
            f"Pre -{window_days}gg (%)": round(((p_center / p_start) - 1.0) * 100.0 if p_start else 0.0, 2),
            f"Post +{window_days}gg (%)": round(((p_end / p_center) - 1.0) * 100.0 if p_center else 0.0, 2),
            f"Intorno ±{window_days}gg (%)": round(((p_end / p_start) - 1.0) * 100.0 if p_start else 0.0, 2),
            "Max up (%)": round(((sub.max() / p_center) - 1.0) * 100.0 if p_center else 0.0, 2),
            "Max down (%)": round(((sub.min() / p_center) - 1.0) * 100.0 if p_center else 0.0, 2),
        })
    return pd.DataFrame(rows).sort_values("Anno", ascending=False)


@st.cache_data(ttl=3600, show_spinner=False)
def run_full_scan(tickers_tuple: tuple[str, ...], period: str, k: int, horizon_days: int, target_ret_pct: float, default_category: str) -> list[dict]:
    tickers = list(tickers_tuple)
    names_map = resolve_company_names(tickers_tuple)
    markets_map = resolve_markets(tickers_tuple, default_category)
    batch_size = 50
    results = []
    progress_bar = st.progress(0, text="Avvio download dati...")
    total = len(tickers)
    for start in range(0, total, batch_size):
        batch = tickers[start : start + batch_size]
        pct = min(start / max(total, 1), 0.99)
        progress_bar.progress(pct, text=f"Analisi blocco {start + 1}–{min(start + batch_size, total)} di {total} titoli...")
        data_map = download_batch(batch, period=period)
        for t in batch:
            df = data_map.get(t)
            if df is not None:
                res = analyze_single_df(
                    t, df, k=k, horizon_days=horizon_days, target_ret_pct=target_ret_pct,
                    company_name=names_map.get(t, t), market_label=markets_map.get(t, default_category or detect_market(t)),
                )
                if res is not None:
                    results.append(res)
    progress_bar.empty()
    return results


def ensure_result_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "Mercato" not in out.columns:
        out["Mercato"] = out["Ticker"].apply(detect_market) if "Ticker" in out.columns else "Altro / Estero"
    out["Mercato"] = out["Mercato"].fillna("Altro / Estero")

    if "Profilo Rischio" not in out.columns:
        out["Profilo Rischio"] = out["Rischio P10"].apply(classify_risk_profile) if "Rischio P10" in out.columns else "Medio"
    else:
        if "Rischio P10" in out.columns:
            m = out["Profilo Rischio"].isna() & out["Rischio P10"].notna()
            out.loc[m, "Profilo Rischio"] = out.loc[m, "Rischio P10"].apply(classify_risk_profile)
        out["Profilo Rischio"] = out["Profilo Rischio"].fillna("Medio")

    if "Qualità Match" not in out.columns:
        out["Qualità Match"] = out["Dist. Media"].apply(classify_match_quality) if "Dist. Media" in out.columns else "Media"
    else:
        if "Dist. Media" in out.columns:
            m = out["Qualità Match"].isna() & out["Dist. Media"].notna()
            out.loc[m, "Qualità Match"] = out.loc[m, "Dist. Media"].apply(classify_match_quality)
        out["Qualità Match"] = out["Qualità Match"].fillna("Media")

    if "Sintesi" not in out.columns:
        out["Sintesi"] = [
            classify_summary(
                float(row.get("Prob. Target", row.get("Prob. >= +10%", 0.0))),
                float(row.get("Rischio P10", -15.0)),
                str(row.get("Qualità Match", "Media")),
            )
            for _, row in out.iterrows()
        ]
    out["Sintesi"] = out["Sintesi"].fillna("Da valutare")
    return out


def _format_fv_cell(col: str, val) -> str:
    if pd.isna(val):
        return "N/D"
    if col in ("Fair Value", "P/E", "P/E Settore", "P/B", "P/B Settore"):
        return f"{float(val):.2f}"
    if col == "Scost. FV (%)":
        return f"{float(val):+.2f}%"
    if col == "Valutazione":
        return str(val).replace("🟢 ", "").replace("🟡 ", "").replace("🔴 ", "").replace("⚪ ", "")
    return str(val)


def render_fv_table_with_header_help(section_key: str, selected_ticker: str, detail_row: pd.Series):
    active_cols = [(col, label, desc) for col, label, desc in FV_COLUMN_SPECS if col in detail_row.index]
    if not active_cols:
        return
    headers_html, cells_html, specs_dict = [], [], {}
    for col, label, desc in active_cols:
        val_str = _format_fv_cell(col, detail_row.get(col, np.nan))
        align = "right" if col in ("Fair Value", "Scost. FV (%)", "P/E", "P/E Settore", "P/B", "P/B Settore") else "left"
        headers_html.append(
            f'<th style="text-align:{align};"><span class="th-wrap"><span>{html.escape(label)}</span>'
            f'<button type="button" class="q-btn" data-col="{html.escape(col)}" title="Clicca per spiegazione">?</button></span></th>'
        )
        cells_html.append(f'<td style="text-align:{align};">{html.escape(val_str)}</td>')
        specs_dict[col] = {"title": label, "val": val_str, "desc": desc}
    specs_js = json.dumps(specs_dict, ensure_ascii=False)
    widget_html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
      * {{ box-sizing: border-box; font-family: "Source Sans Pro", sans-serif; }}
      body {{ margin: 0; padding: 0 0 6px 0; background: transparent; color: #e2e8f0; }}
      .tbl-wrap {{ width: 100%; overflow-x: auto; border: 1px solid rgba(148,163,184,0.22); border-radius: 8px; background: rgba(15,23,42,0.55); }}
      table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
      thead th {{ padding: 9px 10px; font-weight: 600; color: #cbd5e1; background: rgba(30,41,59,0.72); border-bottom: 1px solid rgba(148,163,184,0.22); white-space: nowrap; }}
      .th-wrap {{ display: inline-flex; align-items: center; gap: 6px; }}
      .q-btn {{ display: inline-flex; align-items: center; justify-content: center; width: 16px; height: 16px; border-radius: 999px; border: 1px solid rgba(148,163,184,0.65); background: transparent; color: #cbd5e1; font-size: 11px; font-weight: 700; cursor: pointer; padding: 0; }}
      .q-btn:hover, .q-btn.active {{ background: #3b82f6; border-color: #3b82f6; color: #fff; }}
      tbody td {{ padding: 10px; color: #f8fafc; white-space: nowrap; }}
      .help-box {{ margin-top: 8px; padding: 10px 14px; border-radius: 8px; border: 1px solid rgba(59,130,246,0.55); background: rgba(30,58,138,0.35); color: #e0f2fe; font-size: 13px; display: none; }}
      .help-box.open {{ display: block; }}
      .help-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }}
      .close-x {{ background: none; border: none; color: #93c5fd; font-size: 16px; cursor: pointer; }}
    </style></head><body><div id="root"><div class="tbl-wrap"><table><thead><tr>{"".join(headers_html)}</tr></thead><tbody><tr>{"".join(cells_html)}</tr></tbody></table></div>
    <div id="helpBox" class="help-box"><div class="help-top"><strong id="helpTitle"></strong><button type="button" id="closeHelp" class="close-x">×</button></div><div id="helpText"></div></div></div>
    <script>
      const SPECS = {specs_js}; let activeCol = null;
      const buttons = Array.from(document.querySelectorAll(".q-btn"));
      const box = document.getElementById("helpBox"), titleEl = document.getElementById("helpTitle"), textEl = document.getElementById("helpText"), closeBtn = document.getElementById("closeHelp"), rootEl = document.getElementById("root");
      function syncHeight() {{ const h = Math.max(92, rootEl.scrollHeight + 12); window.parent.postMessage({{ isStreamlitMessage: true, type: "streamlit:setFrameHeight", height: h }}, "*"); }}
      function renderHelp(col) {{ buttons.forEach(b => b.classList.toggle("active", b.dataset.col === col)); if (!col || !SPECS[col]) {{ box.classList.remove("open"); activeCol = null; syncHeight(); return; }} const s = SPECS[col]; titleEl.textContent = s.title + " (" + s.val + ")"; textEl.textContent = s.desc; box.classList.add("open"); activeCol = col; syncHeight(); }}
      buttons.forEach(btn => btn.addEventListener("click", () => renderHelp(activeCol === btn.dataset.col ? null : btn.dataset.col)));
      closeBtn.addEventListener("click", () => renderHelp(null));
      if (window.ResizeObserver) new ResizeObserver(syncHeight).observe(rootEl);
      window.addEventListener("load", syncHeight); setTimeout(syncHeight, 100);
    </script></body></html>"""
    components.html(widget_html, height=185, scrolling=False)


def render_valuation_box(section_key: str, selected_ticker: str, detail_row: pd.Series, context_df: pd.DataFrame | None = None, include_sp500_benchmark: bool = True):
    settore = str(detail_row.get("Settore", "N/D"))
    mercato = str(detail_row.get("Mercato", ""))
    fv = detail_row.get("Fair Value", np.nan)
    scost = detail_row.get("Scost. FV (%)", np.nan)
    val_label = _format_fv_cell("Valutazione", detail_row.get("Valutazione", "N/D"))
    pe = detail_row.get("P/E", np.nan)
    pe_sec = detail_row.get("P/E Settore", np.nan)
    pb = detail_row.get("P/B", np.nan)
    pb_sec = detail_row.get("P/B Settore", np.nan)

    with st.expander(f"Fair Value & Settore ({settore}) — {val_label}", expanded=True):
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Valutazione", val_label)
        v2.metric("Fair Value stimato", f"{float(fv):.2f}" if pd.notna(fv) else "N/D", f"{float(scost):+.2f}% vs prezzo" if pd.notna(scost) else None)
        v3.metric("P/E vs Settore", f"{float(pe):.2f}" if pd.notna(pe) else "N/D", f"Settore: {float(pe_sec):.2f}" if pd.notna(pe_sec) else None)
        v4.metric("P/B vs Settore", f"{float(pb):.2f}" if pd.notna(pb) else "N/D", f"Settore: {float(pb_sec):.2f}" if pd.notna(pb_sec) else None)
        render_fv_table_with_header_help(section_key, selected_ticker, detail_row)
        bench_note = "ETF esclusi dal confronto settoriale." if mercato == "ETF" else f"Mediane settoriali {mercato} (cache 3h)."
        st.caption(f"{bench_note} Soglie: ≤ -15% Sottovalutata, ≥ +15% Sopravvalutata.")


def render_price_and_analogs_detail(section_key: str, selected_ticker: str, detail_row: pd.Series, horizon_days: int, target_ret_pct: float, show_portfolio_checkbox: bool = True, context_df: pd.DataFrame | None = None, include_sp500_benchmark: bool = True):
    analog_df = detail_row["Analoghi"] if "Analoghi" in detail_row else None
    ret_col = detail_row.get("ret_col_label", f"Rend. {horizon_days}gg (%)")
    range_col = st.radio("Orizzonte grafico prezzo", options=["6 mesi", "1 anno", "2 anni", "5 anni"], horizontal=True, key=f"{section_key}_price_range")
    price_df = fetch_price_history(selected_ticker, PRICE_RANGE_MAP[range_col])
    if not price_df.empty:
        price_df = price_df.sort_values("Data").drop_duplicates(subset=["Data"]).copy()
        start_p, end_p = float(price_df["Close"].iloc[0]), float(price_df["Close"].iloc[-1])
        var_pct = ((end_p / start_p) - 1.0) * 100.0 if start_p else 0.0
        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric(f"Variazione ({range_col})", f"{var_pct:+.2f}%")
        pm2.metric("Ultimo prezzo", f"{end_p:.2f}")
        pm3.metric(f"Minimo {range_col}", f"{float(price_df['Close'].min()):.2f}")
        pm4.metric(f"Massimo {range_col}", f"{float(price_df['Close'].max()):.2f}")
        y_vals = price_df["Close"].astype(float)
        fv_val = detail_row.get("Fair Value", np.nan)
        has_fv = pd.notna(fv_val) and float(fv_val) > 0
        y_min_p = float(min(y_vals.min(), float(fv_val))) if has_fv else float(y_vals.min())
        y_max_p = float(max(y_vals.max(), float(fv_val))) if has_fv else float(y_vals.max())
        pad_p = max((y_max_p - y_min_p) * 0.08, 0.01)
        base_price = alt.Chart(price_df).encode(
            x=alt.X("Data:T", title="Data"),
            y=alt.Y("Close:Q", title="Prezzo", scale=alt.Scale(domain=[max(0.0, y_min_p - pad_p), y_max_p + pad_p])),
            tooltip=[alt.Tooltip("Data:T", title="Data"), alt.Tooltip("Close:Q", title="Prezzo", format=".2f")],
        )
        area_layer = base_price.mark_area(line={"color": "#3b82f6", "strokeWidth": 2})
        price_chart = area_layer
        if has_fv:
            fv_float = float(fv_val)
            fv_line = alt.Chart(pd.DataFrame({"y": [fv_float]})).mark_rule(strokeDash=[5, 4], strokeWidth=1.8, color="#22c55e").encode(y="y:Q")
            price_chart = area_layer + fv_line
        st.altair_chart(price_chart.properties(height=280), width="stretch")

    render_valuation_box(section_key, selected_ticker, detail_row, context_df, include_sp500_benchmark)

    if show_portfolio_checkbox:
        sell_set = set(get_sell_watchlist())
        cb_key = f"{section_key}_in_portfolio_{selected_ticker}"
        last_key = f"{section_key}_last_ticker"
        if st.session_state.get(last_key) != selected_ticker or cb_key not in st.session_state:
            st.session_state[last_key] = selected_ticker
            st.session_state[cb_key] = selected_ticker in sell_set
        p_col1, p_col2 = st.columns([1.7, 2.3])
        with p_col1:
            st.checkbox("Aggiungi in portafoglio", key=cb_key, on_change=_toggle_portfolio_ticker, args=(selected_ticker, cb_key))
        with p_col2:
            st.caption(f"In portafoglio (Sell): {len(get_sell_watchlist())} titoli")

    c1, c2 = st.columns([2, 1])
    with c1:
        if isinstance(analog_df, pd.DataFrame) and not analog_df.empty and {"Data", ret_col}.issubset(analog_df.columns):
            plot_df = analog_df.copy()
            plot_df["Data_str"] = plot_df["Data"].astype(str)
            plot_df["Rend_num"] = pd.to_numeric(plot_df[ret_col].astype(str).str.replace("%", "", regex=False).str.replace(",", ".", regex=False).str.strip(), errors="coerce")
            plot_df = plot_df.dropna(subset=["Rend_num"])
            bars = alt.Chart(plot_df).mark_bar().encode(x=alt.X("Data_str:N", sort=None), y=alt.Y("Rend_num:Q"))
            st.altair_chart(bars.properties(height=320), width="stretch")
    with c2:
        if isinstance(analog_df, pd.DataFrame) and not analog_df.empty:
            st.dataframe(analog_df, width="stretch", hide_index=True, height=320)

    with st.expander("Stagionalità storica (±15 sedute intorno alla data odierna)", expanded=True):
        seasonal_df = fetch_seasonal_history(selected_ticker, period="10y")
        win_table = build_seasonal_window_table(seasonal_df, window_days=15)
        if not win_table.empty:
            st.dataframe(win_table, width="stretch", hide_index=True, height=260)


def _apply_filter_preset(section_key: str, mercati_disponibili: list[str], preset: str) -> None:
    st.session_state[f"{section_key}_flt_merc"] = list(mercati_disponibili)
    st.session_state[f"{section_key}_flt_val"] = ["Sottovalutata", "In linea", "Sopravvalutata", "N/D"]
    st.session_state[f"{section_key}_search_txt"] = ""
    if preset == "conservativo":
        st.session_state[f"{section_key}_flt_sintesi"] = ["Favorevole"]
        st.session_state[f"{section_key}_flt_qual"] = ["Alta"]
        st.session_state[f"{section_key}_flt_risk"] = ["Basso"]
        st.session_state[f"{section_key}_flt_regime"] = ["Normale"]
        st.session_state[f"{section_key}_min_prob"] = 30
        st.session_state[f"{section_key}_max_dist"] = 2.0
        st.session_state[f"{section_key}_min_p10"] = -15
    elif preset == "tutti":
        st.session_state[f"{section_key}_flt_sintesi"] = ["Favorevole", "Da valutare", "Cautela"]
        st.session_state[f"{section_key}_flt_qual"] = ["Alta", "Media", "Bassa"]
        st.session_state[f"{section_key}_flt_risk"] = ["Basso", "Medio", "Alto"]
        st.session_state[f"{section_key}_flt_regime"] = ["Normale", "Controtendenza", "Caduta libera"]
        st.session_state[f"{section_key}_min_prob"] = 0
        st.session_state[f"{section_key}_max_dist"] = 5.0
        st.session_state[f"{section_key}_min_p10"] = -50
    else:
        st.session_state[f"{section_key}_flt_sintesi"] = ["Favorevole", "Da valutare"]
        st.session_state[f"{section_key}_flt_qual"] = ["Alta", "Media"]
        st.session_state[f"{section_key}_flt_risk"] = ["Basso", "Medio"]
        st.session_state[f"{section_key}_flt_regime"] = ["Normale", "Controtendenza"]
        st.session_state[f"{section_key}_min_prob"] = 0
        st.session_state[f"{section_key}_max_dist"] = 2.0
        st.session_state[f"{section_key}_min_p10"] = -40


def render_asset_tab(section_key: str, subtitle: str, default_tickers: list[str], default_horizon: int, default_target_ret: float, default_period: str, default_category: str, allow_market_baskets: bool = False):
    st.caption(subtitle)
    OPZIONI_MERCATI = [
        "FTSE MIB Completo (40 titoli .MI)",
        "CAC 40 Completo (40 titoli .PA)",
        "S&P 500 Completo (500 titoli USA)",
        "Personalizzata / Carica File",
    ]
    state_key = f"{section_key}_scan_state"
    has_scan = state_key in st.session_state and bool(st.session_state[state_key].get("tickers"))

    with st.expander("Parametri e paniere", expanded=not has_scan):
        p_col1, p_col2, p_col3, p_col4, p_col5 = st.columns([2.2, 1.4, 1.3, 1.0, 1.1])
        with p_col1:
            if allow_market_baskets:
                mercati_selezionati = st.multiselect("Paniere / Mercato", options=OPZIONI_MERCATI, default=["FTSE MIB Completo (40 titoli .MI)"], key=f"{section_key}_markets")
            else:
                st.text_input("Paniere attivo", value=default_category, disabled=True, key=f"{section_key}_basket_label")
                mercati_selezionati = []
        with p_col2:
            horizon_days = st.slider("Periodo (giorni: 5–250)", 5, 250, max(5, min(250, round(default_horizon / 5) * 5)), step=5, key=f"{section_key}_horizon")
        with p_col3:
            target_ret_pct = st.slider("Rendimento atteso (+%)", 1.0, 50.0, float(default_target_ret), step=1.0, key=f"{section_key}_target_ret")
        with p_col4:
            period_opts = ["1y", "2y", "3y", "5y", "10y"]
            p_idx = period_opts.index(default_period) if default_period in period_opts else 3
            period = st.selectbox("Storico", options=period_opts, index=p_idx, key=f"{section_key}_period")
        with p_col5:
            k_neighbors = st.slider("Analoghi (k)", 10, 60, 30, step=5, key=f"{section_key}_k")

        uploaded_tickers: list[str] = []
        if allow_market_baskets and "Personalizzata / Carica File" in mercati_selezionati:
            uploaded_file = st.file_uploader("Carica file .txt o .csv con i ticker", type=["txt", "csv"], key=f"{section_key}_uploader")
            if uploaded_file is not None:
                uploaded_tickers = parse_tickers(uploaded_file.read().decode("utf-8", errors="ignore"))

        if allow_market_baskets:
            combined_tickers, seen_tickers = [], set()
            for m in mercati_selezionati:
                if m == "FTSE MIB Completo (40 titoli .MI)":
                    lista = FTSE_MIB_TICKERS
                elif m == "CAC 40 Completo (40 titoli .PA)":
                    lista = get_cac40_tickers()
                elif m == "S&P 500 Completo (500 titoli USA)":
                    lista = get_sp500_tickers()
                else:
                    lista = uploaded_tickers
                for t in lista:
                    if t not in seen_tickers:
                        seen_tickers.add(t)
                        combined_tickers.append(t)
            base_list = combined_tickers if combined_tickers else ["ENI.MI", "UCG.MI", "MC.PA", "AAPL"]
        else:
            base_list = list(default_tickers)

        tickers_key, sig_key = f"{section_key}_tickers_text", f"{section_key}_base_sig"
        base_sig = tuple(base_list)
        if st.session_state.get(sig_key) != base_sig:
            st.session_state[sig_key] = base_sig
            st.session_state[tickers_key] = ", ".join(base_list)

        with st.expander(f"Ticker ({len(base_list)} disponibili)", expanded=False):
            tickers_text = st.text_area("Elenco ticker", height=44, label_visibility="collapsed", key=tickers_key)

        include_sp500_bench = True
        if allow_market_baskets:
            include_sp500_bench = st.checkbox("Benchmark Fair Value su intero S&P 500 (500 titoli, cache 3h)", value=True, key=f"{section_key}_sp500_bench")

        run_btn = st.button("Avvia analisi", type="primary", width="stretch", key=f"{section_key}_run_btn")

    if run_btn:
        st.session_state[state_key] = {
            "tickers": tuple(parse_tickers(tickers_text)),
            "period": period,
            "k": k_neighbors,
            "horizon": horizon_days,
            "target_ret": target_ret_pct,
            "sp500_bench": bool(include_sp500_bench),
        }

    if state_key in st.session_state and st.session_state[state_key]["tickers"]:
        cfg = st.session_state[state_key]
        raw_results = run_full_scan(cfg["tickers"], cfg["period"], cfg["k"], cfg["horizon"], cfg["target_ret"], default_category)
        if not raw_results:
            st.warning("Nessun risultato valido trovato.")
            return

        df_res = ensure_result_schema(pd.DataFrame(raw_results))
        sp500_bench_active = bool(cfg.get("sp500_bench", True))
        df_res = enrich_with_fair_value(df_res, include_sp500_benchmark=sp500_bench_active)
        df_res = enrich_with_regime_guard(df_res, downgrade_summary=True)

        h_active, t_active = int(cfg["horizon"]), float(cfg["target_ret"])
        prob_col = f"Prob. >= +{t_active:.1f}% ({h_active}gg)"
        mean_col = f"Rend. Medio {h_active}gg"
        med_col = f"Rend. Mediano {h_active}gg"
        p10_col = f"Rischio P10 {h_active}gg"

        df_res[prob_col] = df_res["Prob. Target"] if "Prob. Target" in df_res.columns else 0.0
        df_res[mean_col] = df_res["Rend. Medio"] if "Rend. Medio" in df_res.columns else 0.0
        df_res[med_col] = df_res["Rend. Mediano"] if "Rend. Mediano" in df_res.columns else 0.0
        df_res[p10_col] = df_res["Rischio P10"]

        mercati_disponibili = sorted(df_res["Mercato"].unique().tolist())
        merc_flt_key, merc_sig_key = f"{section_key}_flt_merc", f"{section_key}_flt_merc_sig"
        if st.session_state.get(merc_sig_key) != tuple(mercati_disponibili):
            st.session_state[merc_sig_key] = tuple(mercati_disponibili)
            st.session_state[merc_flt_key] = mercati_disponibili

        flt_defaults = {
            f"{section_key}_flt_sintesi": ["Favorevole", "Da valutare"],
            f"{section_key}_flt_qual": ["Alta", "Media"],
            f"{section_key}_flt_risk": ["Basso", "Medio"],
            f"{section_key}_flt_val": ["Sottovalutata", "In linea", "Sopravvalutata", "N/D"],
            f"{section_key}_flt_regime": ["Normale", "Controtendenza"],
            f"{section_key}_min_prob": 0,
            f"{section_key}_max_dist": 2.0,
            f"{section_key}_min_p10": -40,
            f"{section_key}_search_txt": "",
        }
        for k_def, v_def in flt_defaults.items():
            if k_def not in st.session_state:
                st.session_state[k_def] = v_def

        _pre_mask = (
            df_res["Mercato"].isin(st.session_state[merc_flt_key])
            & df_res["Sintesi"].isin(st.session_state[f"{section_key}_flt_sintesi"])
            & df_res["Qualità Match"].isin(st.session_state[f"{section_key}_flt_qual"])
            & df_res["Profilo Rischio"].isin(st.session_state[f"{section_key}_flt_risk"])
            & df_res["Valutazione"].isin(st.session_state[f"{section_key}_flt_val"])
            & df_res["Regime"].isin(st.session_state[f"{section_key}_flt_regime"])
            & (df_res[prob_col] >= st.session_state[f"{section_key}_min_prob"])
            & (df_res["Dist. Media"] <= st.session_state[f"{section_key}_max_dist"])
            & (df_res["Rischio P10"] >= st.session_state[f"{section_key}_min_p10"])
        )

        with st.expander(f"Filtri risultati ({int(_pre_mask.sum())}/{len(df_res)} titoli)", expanded=False):
            pr1, pr2, pr3, _ = st.columns([1.2, 1.2, 1.2, 2.4])
            with pr1:
                if st.button("Reset default", width="stretch", key=f"{section_key}_preset_def"):
                    _apply_filter_preset(section_key, mercati_disponibili, "default")
                    st.rerun()
            with pr2:
                if st.button("Conservativo", width="stretch", key=f"{section_key}_preset_cons"):
                    _apply_filter_preset(section_key, mercati_disponibili, "conservativo")
                    st.rerun()
            with pr3:
                if st.button("Mostra tutti", width="stretch", key=f"{section_key}_preset_all"):
                    _apply_filter_preset(section_key, mercati_disponibili, "tutti")
                    st.rerun()

            f_top1, f_top2, f_top3, f_top4, f_top5, f_top6 = st.columns([1, 1, 1, 1, 1, 1])
            with f_top1:
                filtro_mercati = st.multiselect("Mercato", mercati_disponibili, key=merc_flt_key)
            with f_top2:
                filtro_sintesi = st.multiselect("Sintesi", ["Favorevole", "Da valutare", "Cautela"], key=f"{section_key}_flt_sintesi")
            with f_top3:
                filtro_qualita = st.multiselect("Qualità Match", ["Alta", "Media", "Bassa"], key=f"{section_key}_flt_qual")
            with f_top4:
                filtro_rischio = st.multiselect("Profilo Rischio", ["Basso", "Medio", "Alto"], key=f"{section_key}_flt_risk")
            with f_top5:
                filtro_val = st.multiselect("Valutazione FV", ["Sottovalutata", "In linea", "Sopravvalutata", "N/D"], key=f"{section_key}_flt_val")
            with f_top6:
                filtro_regime = st.multiselect("Regime", ["Normale", "Controtendenza", "Caduta libera"], key=f"{section_key}_flt_regime")

            f_bot1, f_bot2, f_bot3 = st.columns([1, 1, 1])
            with f_bot1:
                min_prob = st.slider(f"Prob. minima >= +{t_active:.1f}% (%)", 0, 90, step=5, key=f"{section_key}_min_prob")
            with f_bot2:
                max_dist = st.slider("Dist. Media massima", 0.5, 5.0, step=0.1, key=f"{section_key}_max_dist")
            with f_bot3:
                min_p10 = st.slider("Rischio P10 minimo (%)", -50, 0, step=2, key=f"{section_key}_min_p10")

        search_query = st.text_input("Cerca ticker o azienda", placeholder="es. ENI, banca, AAPL...", key=f"{section_key}_search_txt", label_visibility="collapsed").strip().lower()
        mask = (
            df_res["Mercato"].isin(filtro_mercati)
            & df_res["Sintesi"].isin(filtro_sintesi)
            & df_res["Qualità Match"].isin(filtro_qualita)
            & df_res["Profilo Rischio"].isin(filtro_rischio)
            & df_res["Valutazione"].isin(filtro_val)
            & df_res["Regime"].isin(filtro_regime)
            & (df_res[prob_col] >= min_prob)
            & (df_res["Dist. Media"] <= max_dist)
            & (df_res["Rischio P10"] >= min_p10)
        )
        if search_query:
            mask = mask & (
                df_res["Ticker"].astype(str).str.lower().str.contains(search_query, na=False)
                | df_res["Azienda"].astype(str).str.lower().str.contains(search_query, na=False)
            )

        df_filtered = df_res[mask].sort_values(by=[prob_col, med_col], ascending=[False, False]).reset_index(drop=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("Strumenti analizzati", len(df_res))
        col2.metric("Strumenti dopo i filtri", len(df_filtered))
        col3.metric("Miglior opportunità", df_filtered.iloc[0]["Ticker"] if not df_filtered.empty else "—", f"{df_filtered.iloc[0][prob_col]}%" if not df_filtered.empty else "—")

        cols_display = [
            "Ticker", "Azienda", "Mercato", "Regime", "Sintesi", "Profilo Rischio", "Qualità Match",
            "Prezzo", "Rend. 5gg (%)", "DD 60gg (%)", prob_col, mean_col, med_col, p10_col, "Dist. Media",
        ]
        df_view = df_filtered[cols_display].copy()
        df_view["Regime"] = df_view["Regime"].map({"Normale": "🟢 Normale", "Controtendenza": "⚠️ Controtendenza", "Caduta libera": "🛑 Caduta libera"}).fillna(df_view["Regime"])
        df_view["Sintesi"] = df_view["Sintesi"].map({"Favorevole": "🟢 Favorevole", "Da valutare": "🟡 Da valutare", "Cautela": "🔴 Cautela"}).fillna(df_view["Sintesi"])
        df_view["Profilo Rischio"] = df_view["Profilo Rischio"].map({"Basso": "🟢 Basso", "Medio": "🟡 Medio", "Alto": "🔴 Alto"}).fillna(df_view["Profilo Rischio"])
        df_view["Qualità Match"] = df_view["Qualità Match"].map({"Alta": "🟢 Alta", "Media": "🟡 Media", "Bassa": "🔴 Bassa"}).fillna(df_view["Qualità Match"])

        def _color_signed(val):
            try:
                v = float(val)
                if v > 0:
                    return "color: #4ade80;"
                if v < 0:
                    return "color: #f87171;"
            except Exception:
                pass
            return ""

        styled_view = df_view.style.map(_color_signed, subset=["Rend. 5gg (%)", "DD 60gg (%)", mean_col, med_col, p10_col])
        event = st.dataframe(
            styled_view,
            column_config={
                "Regime": st.column_config.TextColumn("Regime", width="small"),
                "Prezzo": st.column_config.NumberColumn("Prezzo", format="%.2f"),
                "Rend. 5gg (%)": st.column_config.NumberColumn("Rend. 5gg", format="%+.2f%%"),
                "DD 60gg (%)": st.column_config.NumberColumn("DD 60gg", format="%+.2f%%"),
                prob_col: st.column_config.ProgressColumn(prob_col, min_value=0, max_value=100, format="%.1f%%"),
                mean_col: st.column_config.NumberColumn(mean_col, format="%+.2f%%"),
                med_col: st.column_config.NumberColumn(med_col, format="%+.2f%%"),
                p10_col: st.column_config.NumberColumn(p10_col, format="%+.2f%%"),
                "Dist. Media": st.column_config.NumberColumn("Dist. Media", format="%.2f"),
            },
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"{section_key}_table_sel",
        )

        if not df_filtered.empty:
            nav_idx_key, last_tbl_sel_key = f"{section_key}_nav_idx", f"{section_key}_last_tbl_sel"
            sel_rows = event.selection.rows if event and event.selection else []
            tbl_idx = sel_rows[0] if sel_rows and sel_rows[0] < len(df_filtered) else None
            if tbl_idx is not None and tbl_idx != st.session_state.get(last_tbl_sel_key):
                st.session_state[nav_idx_key] = tbl_idx
                st.session_state[last_tbl_sel_key] = tbl_idx
            selected_idx = int(st.session_state.get(nav_idx_key, 0))
            if selected_idx >= len(df_filtered) or selected_idx < 0:
                selected_idx = 0
                st.session_state[nav_idx_key] = 0
            detail_row = df_filtered.iloc[selected_idx]
            render_price_and_analogs_detail(section_key, str(detail_row["Ticker"]), detail_row, h_active, t_active, True, df_res, sp500_bench_active)
    else:
        st.info("Imposta i parametri qui sopra e clicca su **Avvia analisi**.")


def _bias_label(row: pd.Series) -> str:
    med = float(row.get("Rend. Mediano", 0.0))
    p10 = float(row.get("Rischio P10", 0.0))
    if med < -1.5 or p10 < -18.0:
        return "Ribassista"
    if med > 1.5 and p10 > -12.0:
        return "Rialzista"
    return "Neutro"


def render_sell_portfolio_tab():
    watchlist = get_sell_watchlist()
    current_pid = get_portfolio_id()
    if "sell_pending_pid" in st.session_state:
        st.session_state["sell_id_input"] = st.session_state.pop("sell_pending_pid")
    elif "sell_id_input" not in st.session_state:
        st.session_state["sell_id_input"] = current_pid
    if not watchlist:
        st.info("Nessun titolo in portafoglio.")
        return

    raw_results = run_full_scan(tuple(watchlist), period="5y", k=30, horizon_days=15, target_ret_pct=10.0, default_category="Portafoglio")
    if not raw_results:
        st.warning("Impossibile calcolare le metriche per i ticker in portafoglio.")
        return

    df_sell = ensure_result_schema(pd.DataFrame(raw_results))
    df_sell = enrich_with_fair_value(df_sell, include_sp500_benchmark=True)
    df_sell = enrich_with_regime_guard(df_sell, downgrade_summary=True)
    df_sell["Bias"] = [_bias_label(r) for _, r in df_sell.iterrows()]
    cols_sell = ["Ticker", "Azienda", "Regime", "Bias", "Prezzo", "Rend. 5gg (%)", "Rischio P10", "Sintesi"]
    st.dataframe(df_sell[cols_sell], width="stretch", hide_index=True)


with st.sidebar:
    st.markdown("### Gestione dati")
    st.caption("Valutazioni in cache 3h, prezzi e analoghi 1h, guardia anti-caduta attiva.")
    if st.button("Svuota cache dati", width="stretch", key="sidebar_clear_cache"):
        st.cache_data.clear()
        st.rerun()

st.title("Scanner Mercati")
tab_azioni, tab_etf, tab_sell = st.tabs(["Azioni", "ETF", "Sell / Portafoglio"])
with tab_azioni:
    render_asset_tab("azioni", "Analisi kNN su azioni.", FTSE_MIB_TICKERS, 15, 10.0, "5y", "Azioni", True)
with tab_etf:
    render_asset_tab("etf", "Analisi kNN su ETF principali.", sorted(list(ETF_PRINCIPALI)), 20, 5.0, "5y", "ETF", False)
with tab_sell:
    render_sell_portfolio_tab()
