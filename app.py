import io
import re

import altair as alt
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from scanner import (
    ETF_PRINCIPALI,
    FONDI_PREDEFINITI,
    NOMI_FTSE_MIB,
    TITOLI_STATO_ETF,
    TUTTI_NOMI_NOTI,
    analyze_single_df,
    classify_match_quality,
    classify_risk_profile,
    classify_summary,
    detect_market,
    download_batch,
)

st.set_page_config(
    page_title="Scanner Mercati — Analoghi Storici",
    layout="wide",
)

FTSE_MIB_TICKERS = sorted(list(NOMI_FTSE_MIB.keys()))

WATCHLIST_USA_BASE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA",
    "AMD", "AVGO", "NFLX", "CRM", "PLTR", "COIN", "UBER",
]


@st.cache_data(ttl=86400, show_spinner=False)
def get_sp500_names_and_tickers() -> dict[str, str]:
    """Recupera ticker e nome esteso dei componenti S&P 500 da Wikipedia."""
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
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
    """Recupera l'elenco aggiornato dei componenti S&P 500 da Wikipedia."""
    mapping = get_sp500_names_and_tickers()
    if len(mapping) > 50:
        return sorted(list(mapping.keys()))
    st.warning("S&P 500 da Wikipedia non disponibile; uso lista USA base.")
    return WATCHLIST_USA_BASE


@st.cache_data(ttl=86400, show_spinner=False)
def get_nasdaq100_names_and_tickers() -> dict[str, str]:
    """Recupera ticker e nome esteso dei componenti NASDAQ 100 da Wikipedia."""
    try:
        url = "https://en.wikipedia.org/wiki/Nasdaq-100"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        for tbl in tables:
            cols = [str(c).strip() for c in tbl.columns]
            col_ticker = "Ticker" if "Ticker" in cols else ("Symbol" if "Symbol" in cols else None)
            col_name = next((c for c in cols if c in ["Company", "Name", "Security"]), None)
            if col_ticker:
                mapping: dict[str, str] = {}
                for _, row in tbl.iterrows():
                    sym = str(row.get(col_ticker, "")).replace(".", "-").strip().upper()
                    comp = str(row.get(col_name, "")).strip() if col_name else sym
                    if sym and sym != "NAN":
                        mapping[sym] = comp if comp and comp != "NAN" else sym
                if len(mapping) >= 20:
                    return mapping
        return {}
    except Exception:
        return {}


@st.cache_data(ttl=86400, show_spinner=False)
def get_nasdaq100_tickers() -> list[str]:
    """Recupera l'elenco aggiornato dei componenti NASDAQ 100 da Wikipedia."""
    mapping = get_nasdaq100_names_and_tickers()
    if len(mapping) >= 20:
        return sorted(list(mapping.keys()))
    st.warning("NASDAQ 100 da Wikipedia non disponibile; uso lista USA base.")
    return WATCHLIST_USA_BASE


@st.cache_data(ttl=86400, show_spinner=False)
def resolve_company_names(tickers_tuple: tuple[str, ...]) -> dict[str, str]:
    """Restituisce il nome esteso per ciascun ticker usando dizionari noti e fallback yfinance."""
    known_names: dict[str, str] = {}
    known_names.update(TUTTI_NOMI_NOTI)
    known_names.update(get_sp500_names_and_tickers())
    known_names.update(get_nasdaq100_names_and_tickers())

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
    """Associa a ciascun ticker il mercato/paniere di riferimento in modo discreto."""
    sp500 = set(get_sp500_names_and_tickers().keys())
    nasdaq100 = set(get_nasdaq100_names_and_tickers().keys())

    market_map: dict[str, str] = {}
    for t in tickers_tuple:
        tu = t.upper().strip()
        if tu in ETF_PRINCIPALI:
            market_map[t] = "ETF"
        elif tu in FONDI_PREDEFINITI:
            market_map[t] = "Fondi"
        elif tu in TITOLI_STATO_ETF:
            market_map[t] = "Titoli di Stato (ETF)"
        elif tu.endswith(".MI") or tu in NOMI_FTSE_MIB:
            market_map[t] = "FTSE MIB"
        elif tu in nasdaq100:
            market_map[t] = "NASDAQ 100"
        elif tu in sp500:
            market_map[t] = "S&P 500"
        elif "." not in tu:
            market_map[t] = "USA"
        else:
            market_map[t] = default_category or detect_market(tu)
    return market_map


@st.cache_data(ttl=3600, show_spinner=False)
def run_full_scan(
    tickers_tuple: tuple[str, ...],
    period: str,
    k: int,
    horizon_days: int,
    target_ret_pct: float,
    default_category: str,
) -> list[dict]:
    """Esegue la scansione a blocchi di 50 titoli con cache di 1 ora."""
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
        progress_bar.progress(
            pct,
            text=f"Analisi blocco {start + 1}–{min(start + batch_size, total)} di {total} titoli...",
        )

        data_map = download_batch(batch, period=period)
        for t in batch:
            df = data_map.get(t)
            if df is not None:
                res = analyze_single_df(
                    t,
                    df,
                    k=k,
                    horizon_days=horizon_days,
                    target_ret_pct=target_ret_pct,
                    company_name=names_map.get(t, t),
                    market_label=markets_map.get(t, default_category or detect_market(t)),
                )
                if res is not None:
                    results.append(res)

    progress_bar.empty()
    return results


def parse_tickers(raw_text: str) -> list[str]:
    tokens = re.split(r"[,;\s\n\r]+", raw_text.upper().strip())
    seen = set()
    clean = []
    for tok in tokens:
        if tok and tok not in seen:
            seen.add(tok)
            clean.append(tok)
    return clean


def ensure_result_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Garantisce la presenza e la coerenza delle colonne attese in df_res."""
    out = df.copy()

    if "Mercato" not in out.columns:
        out["Mercato"] = (
            out["Ticker"].apply(detect_market) if "Ticker" in out.columns else "Altro / Estero"
        )
    out["Mercato"] = out["Mercato"].fillna("Altro / Estero")

    if "Profilo Rischio" not in out.columns:
        if "Rischio P10" in out.columns:
            out["Profilo Rischio"] = out["Rischio P10"].apply(classify_risk_profile)
        else:
            out["Profilo Rischio"] = "Medio"
    else:
        if "Rischio P10" in out.columns:
            missing_risk = out["Profilo Rischio"].isna() & out["Rischio P10"].notna()
            out.loc[missing_risk, "Profilo Rischio"] = out.loc[missing_risk, "Rischio P10"].apply(
                classify_risk_profile
            )
        out["Profilo Rischio"] = out["Profilo Rischio"].fillna("Medio")

    if "Qualità Match" not in out.columns:
        if "Dist. Media" in out.columns:
            out["Qualità Match"] = out["Dist. Media"].apply(classify_match_quality)
        else:
            out["Qualità Match"] = "Media"
    else:
        if "Dist. Media" in out.columns:
            missing_qual = out["Qualità Match"].isna() & out["Dist. Media"].notna()
            out.loc[missing_qual, "Qualità Match"] = out.loc[missing_qual, "Dist. Media"].apply(
                classify_match_quality
            )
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


def render_asset_tab(
    section_key: str,
    subtitle: str,
    default_tickers: list[str],
    default_horizon: int,
    default_target_ret: float,
    default_period: str,
    default_category: str,
    allow_market_baskets: bool = False,
):
    """Renderizza una scheda completa (Azioni, ETF, Fondi o Titoli di Stato)."""
    st.caption(subtitle)

    OPZIONI_MERCATI = [
        "FTSE MIB Completo (40 titoli .MI)",
        "NASDAQ 100 (USA)",
        "S&P 500 Completo (500 titoli USA)",
        "Watchlist USA Rapida",
        "Personalizzata / Carica File",
    ]

    with st.container(border=True):
        p_col1, p_col2, p_col3, p_col4, p_col5 = st.columns([2.2, 1.4, 1.3, 1.0, 1.1])

        with p_col1:
            if allow_market_baskets:
                mercati_selezionati = st.multiselect(
                    "Paniere / Mercato",
                    options=OPZIONI_MERCATI,
                    default=["FTSE MIB Completo (40 titoli .MI)"],
                    key=f"{section_key}_markets",
                    help="Puoi combinare più panieri (es. FTSE MIB + S&P 500) o caricare una lista personalizzata.",
                )
            else:
                st.text_input(
                    "Paniere attivo",
                    value=default_category,
                    disabled=True,
                    key=f"{section_key}_basket_label",
                )
                mercati_selezionati = []

        with p_col2:
            horizon_days = st.slider(
                "Periodo (giorni: 5–252)",
                min_value=5,
                max_value=252,
                value=default_horizon,
                step=1,
                key=f"{section_key}_horizon",
                help="Orizzonte temporale futuro in sedute di borsa su cui vengono misurati i rendimenti degli analoghi.",
            )

        with p_col3:
            target_ret_pct = st.slider(
                "Rendimento atteso (+%)",
                min_value