from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import io
import json
import logging
from pathlib import Path
import re
import secrets
import string
import time
from urllib.parse import quote

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf

# Silenzia i log verbosi di yfinance/requests (es. raffica di HTTP Error 401)
for _lg in ("yfinance", "urllib3", "requests"):
    logging.getLogger(_lg).setLevel(logging.CRITICAL)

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
    .st-key-azioni_star_btn,
    .st-key-etf_star_btn,
    [class*="st-key-azioni_star_btn_"],
    [class*="st-key-etf_star_btn_"] {
        display: flex;
        justify-content: flex-start;
        align-items: center;
    }
    [class*="st-key-azioni_star_btn_"] button,
    [class*="st-key-etf_star_btn_"] button,
    [class*="st-key-azioni_star_btn_"] button:hover,
    [class*="st-key-etf_star_btn_"] button:focus,
    [class*="st-key-azioni_star_btn_"] button:active,
    [class*="st-key-etf_star_btn_"] button:focus-visible {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 2px !important;
        min-height: 0 !important;
        height: auto !important;
        width: auto !important;
        font-size: 1.55rem !important;
        font-weight: 400 !important;
        line-height: 1 !important;
        color: #facc15 !important;
        display: inline-flex !important;
        align-items: center !important;
        white-space: nowrap !important;
    }
    [data-testid="stMetric"],
    .struct-card {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 12px 14px;
    }
    .struct-card-label {
        font-size: 0.875rem;
        color: #94a3b8;
    }
    .struct-card-value {
        font-size: 1.5rem;
        margin: 4px 0;
        color: #f8fafc;
    }
    .struct-card-sub {
        font-size: 0.8rem;
        margin-top: 2px;
    }
    @media (max-width: 640px) {
        [data-testid="stMetric"] {
            padding: 8px 10px;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.25rem !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.78rem !important;
        }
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
            timeout=7,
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
            timeout=7,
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
    st.warning("S&P 500 da Wikipedia non disponibile; uso lista USA di fallback.")
    return ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA"]


@st.cache_data(ttl=86400, show_spinner=False)
def get_cac40_names_and_tickers() -> dict[str, str]:
    """Recupera ticker e nome esteso dei componenti CAC 40 da Wikipedia, con fallback locale."""
    try:
        url = "https://en.wikipedia.org/wiki/CAC_40"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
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
    """Restituisce l'elenco dei ticker del CAC 40."""
    mapping = get_cac40_names_and_tickers()
    return sorted(list(mapping.keys())) if mapping else sorted(list(CAC40_BASE.keys()))


@st.cache_data(ttl=86400, show_spinner=False)
def resolve_company_names(tickers_tuple: tuple[str, ...]) -> dict[str, str]:
    """Restituisce il nome esteso per ciascun ticker usando dizionari noti e fallback yfinance."""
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
    """Associa a ciascun ticker il mercato/paniere di riferimento in modo discreto."""
    sp500 = set(get_sp500_names_and_tickers().keys())
    cac40 = set(get_cac40_names_and_tickers().keys()) | set(CAC40_BASE.keys())

    market_map: dict[str, str] = {}
    for t in tickers_tuple:
        tu = t.upper().strip()
        if tu in ETF_PRINCIPALI:
            market_map[t] = "ETF"
        elif tu in NOMI_FTSE_MIB:
            market_map[t] = "FTSE MIB"
        elif tu.endswith(".MI"):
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


@st.cache_data(ttl=86400, show_spinner=False)
def load_fallback_valuations() -> dict[str, dict]:
    """Carica multipli e settori di riserva da data/valuations_fallback.csv se presente."""
    csv_path = Path("data/valuations_fallback.csv")
    if not csv_path.exists():
        return {}
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return {}

    out: dict[str, dict] = {}
    for _, r in df.iterrows():
        sym = str(r.get("Ticker", "")).strip().upper()
        if not sym:
            continue
        qtype = str(r.get("QuoteType", "EQUITY") or "EQUITY").strip().upper()
        sector = str(r.get("Settore", "N/D") or "N/D").strip()
        pe = _safe_pos_float(r.get("PE"))
        pb = _safe_pos_float(r.get("PB"))
        target_p = _safe_pos_float(r.get("TargetPrice"))
        eps = _safe_pos_float(r.get("EPS"))
        bvps = _safe_pos_float(r.get("BVPS"))
        has_any = any(x is not None for x in (pe, pb, target_p, eps, bvps))
        out[sym] = {
            "QuoteType": qtype,
            "Settore": sector if sector else "N/D",
            "PE": pe,
            "PB": pb,
            "TargetPrice": target_p,
            "EPS": eps,
            "BVPS": bvps,
            "_ok": (qtype == "ETF") or has_any,
            "_reason": "fallback_csv",
            "_source": "fallback_csv",
        }
    return out


def _merge_with_fallback(sym: str, entry: dict | None, fallback_map: dict[str, dict]) -> dict:
    """Logica live-first: i dati live validi prevalgono; il CSV completa solo i buchi o i fallimenti."""
    empty = {
        "QuoteType": "",
        "Settore": "N/D",
        "PE": None,
        "PB": None,
        "TargetPrice": None,
        "EPS": None,
        "BVPS": None,
        "_ok": False,
        "_reason": "info_vuoto",
        "_used_fallback": False,
        "_source": "none",
    }
    live = dict(entry or {})
    live_ok = bool(live.get("_ok")) and str(live.get("_reason", "")) == "ok"

    base = dict(empty)
    base["_reason"] = str(live.get("_reason", "info_vuoto"))

    if live.get("QuoteType"):
        base["QuoteType"] = str(live["QuoteType"]).strip().upper()
    if live.get("Settore") and str(live.get("Settore")).strip() not in ("", "N/D"):
        base["Settore"] = str(live["Settore"]).strip()
    for field in ("PE", "PB", "TargetPrice", "EPS", "BVPS"):
        val = _safe_pos_float(live.get(field))
        if val is not None:
            base[field] = val

    fb = fallback_map.get(sym)
    used_fb = False

    if fb:
        if not base.get("QuoteType") and fb.get("QuoteType"):
            base["QuoteType"] = fb["QuoteType"]
            used_fb = True
        if (not base.get("Settore") or base.get("Settore") == "N/D") and fb.get("Settore") not in (None, "", "N/D"):
            base["Settore"] = fb["Settore"]
            used_fb = True
        for field in ("PE", "PB", "TargetPrice", "EPS", "BVPS"):
            fb_val = _safe_pos_float(fb.get(field))
            if _safe_pos_float(base.get(field)) is None and fb_val is not None:
                base[field] = fb_val
                used_fb = True

    has_any = any(
        _safe_pos_float(base.get(f)) is not None
        for f in ("PE", "PB", "TargetPrice", "EPS", "BVPS")
    )
    is_etf = str(base.get("QuoteType", "")).upper() == "ETF"

    if live_ok and not used_fb:
        base["_ok"] = True
        base["_source"] = "live"
    elif live_ok and used_fb:
        base["_ok"] = True
        base["_reason"] = "parziale_fallback"
        base["_source"] = "misto"
    elif is_etf or has_any:
        base["_ok"] = True
        base["_reason"] = "fallback_csv"
        base["_source"] = "fallback_csv"
    else:
        base["_ok"] = False
        base["_source"] = "none"

    base["_used_fallback"] = used_fb
    return base


@st.cache_data(ttl=10800, show_spinner=False)
def _fetch_valuation_snapshot_cached(tickers_tuple: tuple[str, ...]) -> dict[str, dict]:
    """Recupera settore e multipli da yfinance con circuit breaker su 401/429."""
    tickers = tuple(sorted({str(t).strip().upper() for t in tickers_tuple if str(t).strip()}))
    out: dict[str, dict] = {}
    empty = {
        "QuoteType": "",
        "Settore": "N/D",
        "PE": None,
        "PB": None,
        "TargetPrice": None,
        "EPS": None,
        "BVPS": None,
        "_ok": False,
        "_reason": "info_vuoto",
    }

    consecutive_auth_errors = 0
    circuit_open = False

    def _fetch_one(sym: str) -> tuple[str, dict, bool]:
        nonlocal consecutive_auth_errors, circuit_open
        if circuit_open:
            return sym, {**empty, "_reason": "circuit_open_401"}, True

        for attempt in range(2):
            try:
                tkr = yf.Ticker(sym)
                info = tkr.info or {}
                quote_type = str(info.get("quoteType") or "").strip().upper()
                sector = str(info.get("sector") or info.get("quoteType") or "N/D").strip()
                pe = _safe_pos_float(info.get("trailingPE"))
                fwd_pe = _safe_pos_float(info.get("forwardPE"))
                pb = _safe_pos_float(info.get("priceToBook"))
                target_mean = _safe_pos_float(info.get("targetMeanPrice"))
                eps = _safe_pos_float(info.get("trailingEps"))
                bvps = _safe_pos_float(info.get("bookValue"))
                has_any = any(x is not None for x in (pe, fwd_pe, pb, target_mean, eps, bvps))
                ok = (quote_type == "ETF") or has_any
                return sym, {
                    "QuoteType": quote_type,
                    "Settore": sector if sector else "N/D",
                    "PE": pe if pe is not None else fwd_pe,
                    "PB": pb,
                    "TargetPrice": target_mean,
                    "EPS": eps,
                    "BVPS": bvps,
                    "_ok": ok,
                    "_reason": "ok" if ok else "multipli_assenti",
                }, False
            except Exception as exc:
                msg = str(exc)
                is_auth = ("401" in msg) or ("429" in msg) or ("Unauthorized" in msg)
                if is_auth:
                    consecutive_auth_errors += 1
                    if consecutive_auth_errors >= 5:
                        circuit_open = True
                    if attempt == 0 and not circuit_open:
                        time.sleep(0.5)
                        continue
                    return sym, {**empty, "_reason": "auth_401_429"}, True
                return sym, {**empty, "_reason": f"errore:{type(exc).__name__}"}, False

        return sym, empty, False

    max_workers = min(2, max(1, len(tickers)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_one, t) for t in tickers]
        for fut in as_completed(futures):
            sym, payload, _ = fut.result()
            out[sym] = payload

    return out


def fetch_valuation_snapshot(tickers_tuple: tuple[str, ...]) -> dict[str, dict]:
    """Wrapper con cache sessione e fallback CSV per evitare N/D quando Yahoo risponde 401/429."""
    tickers = tuple(sorted({str(t).strip().upper() for t in tickers_tuple if str(t).strip()}))
    cached = _fetch_valuation_snapshot_cached(tickers)
    fallback_map = load_fallback_valuations()
    failed_cache = st.session_state.setdefault("_fv_failed_cache", {})
    now = time.time()
    out: dict[str, dict] = {}
    retry_syms: list[str] = []

    for sym in tickers:
        entry = cached.get(sym)
        if entry and entry.get("_ok"):
            out[sym] = _merge_with_fallback(sym, entry, fallback_map)
            failed_cache.pop(sym, None)
        elif entry and entry.get("_reason") in ("auth_401_429", "circuit_open_401"):
            merged = _merge_with_fallback(sym, entry, fallback_map)
            failed_cache[sym] = {"ts": now, "data": merged}
            out[sym] = merged
        else:
            prev = failed_cache.get(sym)
            if prev and (now - prev.get("ts", 0.0)) < 300:
                out[sym] = _merge_with_fallback(sym, prev["data"], fallback_map)
            else:
                retry_syms.append(sym)

    for sym in retry_syms:
        entry = cached.get(sym, {})
        merged = _merge_with_fallback(sym, entry, fallback_map)
        if merged.get("_ok"):
            failed_cache.pop(sym, None)
        else:
            failed_cache[sym] = {"ts": now, "data": merged}
        out[sym] = merged

    return out


def _index_medians_by_sector(index_tickers: tuple[str, ...]) -> tuple[dict[str, float], dict[str, float]]:
    """Calcola mediane settoriali P/E e P/B sull'intero indice (cached 3h via snapshot)."""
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
    pe_med = (
        pd.to_numeric(df_idx["PE"], errors="coerce")
        .groupby(df_idx["Settore"])
        .median()
        .dropna()
        .to_dict()
    )
    pb_med = (
        pd.to_numeric(df_idx["PB"], errors="coerce")
        .groupby(df_idx["Settore"])
        .median()
        .dropna()
        .to_dict()
    )
    return pe_med, pb_med


def enrich_with_fair_value(
    df_res: pd.DataFrame,
    include_sp500_benchmark: bool = False,
) -> pd.DataFrame:
    """
    Calcola Fair Value stimato confrontando multipli (P/E, P/B) con le mediane di settore.
    - FTSE MIB, CAC 40 e (di default) S&P 500: su indice completo (cache 3h).
    - ETF: esclusi dal confronto settoriale (Fair Value / Scost. FV -> N/D).
    - Allineato tra Azioni e Sell / Portafoglio inferendo il mercato reale del ticker.
    """
    out = df_res.copy()
    tickers = tuple(out["Ticker"].astype(str).str.upper().unique().tolist())
    snap = fetch_valuation_snapshot(tickers)

    sectors, pe_vals, pb_vals, target_vals, eps_vals, bvps_vals, qtypes, fb_flags, sources = (
        [], [], [], [], [], [], [], [], []
    )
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
        fb_flags.append(bool(info.get("_used_fallback", False)))
        sources.append(str(info.get("_source", "none")))

    out["_QuoteType"] = qtypes
    out["Settore"] = sectors
    out["P/E"] = pe_vals
    out["P/B"] = pb_vals
    out["_TargetPrice"] = target_vals
    out["_EPS"] = eps_vals
    out["_BVPS"] = bvps_vals
    out["_UsedFallback"] = fb_flags
    out["_Source"] = sources

    inferred_markets = resolve_markets(tickers, "")
    effective_market = out["Mercato"].astype(str).where(
        out["Mercato"].astype(str).isin(["FTSE MIB", "CAC 40", "S&P 500", "ETF"]),
        out["Ticker"].astype(str).str.upper().map(lambda t: inferred_markets.get(t, "Altro / Estero")),
    )

    non_etf_mask = (
        (out["_QuoteType"] != "ETF")
        & (out["Mercato"] != "ETF")
        & (effective_market != "ETF")
    )
    pe_series = pd.to_numeric(out["P/E"], errors="coerce")
    pb_series = pd.to_numeric(out["P/B"], errors="coerce")
    local_pe_med = pe_series.where(non_etf_mask).groupby(out["Settore"]).transform("median")
    local_pb_med = pb_series.where(non_etf_mask).groupby(out["Settore"]).transform("median")

    needed_markets = set(effective_market.loc[non_etf_mask].astype(str).unique().tolist())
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

        mkt = str(effective_market.iloc[idx])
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

    fair_values = []
    val_diffs_pct = []
    val_labels = []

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
    """Scarica la serie storica dei prezzi di chiusura per il grafico di dettaglio."""
    try:
        df = yf.download(
            tickers=ticker,
            period=period,
            interval="1d",
            auto_adjust=True,
            threads=False,
            progress=False,
        )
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



@st.cache_data(ttl=43200, show_spinner=False)
def fetch_financial_events(ticker: str) -> dict:
    """Recupera prossime date utili e dividendi da yfinance (cache 12h)."""
    out = {
        "earnings_date": None,
        "ex_dividend_date": None,
        "dividend_date": None,
        "source": "none",
    }
    try:
        tkr = yf.Ticker(ticker)
        cal = tkr.calendar
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if isinstance(ed, (list, tuple)) and ed:
                out["earnings_date"] = pd.to_datetime(ed[0], errors="coerce")
            elif ed is not None:
                out["earnings_date"] = pd.to_datetime(ed, errors="coerce")
            out["ex_dividend_date"] = pd.to_datetime(cal.get("Ex-Dividend Date"), errors="coerce")
            out["dividend_date"] = pd.to_datetime(cal.get("Dividend Date"), errors="coerce")
            out["source"] = "calendar"
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            for key, target in (
                ("Earnings Date", "earnings_date"),
                ("Ex-Dividend Date", "ex_dividend_date"),
                ("Dividend Date", "dividend_date"),
            ):
                if key in cal.index:
                    val = cal.loc[key].dropna()
                    if not val.empty:
                        out[target] = pd.to_datetime(val.iloc[0], errors="coerce")
            out["source"] = "calendar"
    except Exception:
        pass

    for k in ("earnings_date", "ex_dividend_date", "dividend_date"):
        ts = out.get(k)
        if ts is not None and not pd.isna(ts):
            ts = pd.Timestamp(ts)
            if getattr(ts, "tzinfo", None) is not None:
                ts = ts.tz_localize(None)
            out[k] = ts.normalize()
        else:
            out[k] = None
    return out


def _fmt_event_date(ts: pd.Timestamp | None, today: pd.Timestamp) -> tuple[str, str | None]:
    if ts is None or pd.isna(ts):
        return "N/D", None
    delta_days = int((ts - today).days)
    date_str = ts.strftime("%d/%m/%Y")
    if delta_days == 0:
        return date_str, "oggi"
    if delta_days > 0:
        return date_str, f"tra {delta_days}gg"
    return date_str, f"{abs(delta_days)}gg fa"


def render_financial_events_box(selected_ticker: str):
    """Mostra prossime date utili e pagamento dividendo (formato GG/MM/AAAA) con avviso entro 10gg."""
    ev = fetch_financial_events(selected_ticker)
    today = pd.Timestamp.today().normalize()

    ed_str, ed_delta = _fmt_event_date(ev.get("earnings_date"), today)
    pay_str, pay_delta = _fmt_event_date(ev.get("dividend_date"), today)

    warnings = []
    ed_ts = ev.get("earnings_date")
    if ed_ts is not None and not pd.isna(ed_ts):
        d = int((ed_ts - today).days)
        if 0 <= d <= 10:
            warnings.append(f"Trimestrale tra {d}gg ({ed_ts.strftime('%d/%m/%Y')})")

    with st.expander("Eventi finanziari (calendario)", expanded=False):
        e1, e2 = st.columns(2)
        e1.metric("Prossima trimestrale", ed_str, ed_delta)
        e2.metric("Pagamento dividendo", pay_str, pay_delta)

        if warnings:
            st.warning(
                "Attenzione: " + " · ".join(warnings)
                + ". Gli analoghi kNN e i livelli tecnici possono reagire con gap o maggiore volatilità."
            )
        st.caption(
            "Fonte: Yahoo Finance calendar (cache 12h, formato GG/MM/AAAA). "
            "Su alcuni titoli europei le date possono risultare N/D."
        )


def build_seasonal_window_table(
    price_df: pd.DataFrame,
    window_days: int = 15,
    ref_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Tabella della finestra [-window_days, +window_days] intorno alla data di consultazione negli anni passati."""
    if price_df is None or price_df.empty:
        return pd.DataFrame()

    df = price_df.sort_values("Data").drop_duplicates(subset=["Data"]).reset_index(drop=True)
    dates = pd.to_datetime(df["Data"])
    closes = df["Close"].to_numpy(dtype=float)

    today = (
        pd.Timestamp.today().normalize()
        if ref_date is None
        else pd.Timestamp(ref_date).normalize()
    )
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

        p_center = closes[pos]
        p_start = closes[i_start]
        p_end = closes[i_end]
        sub = closes[i_start : i_end + 1]

        pre_pct = ((p_center / p_start) - 1.0) * 100.0 if p_start else 0.0
        post_pct = ((p_end / p_center) - 1.0) * 100.0 if p_center else 0.0
        win_pct = ((p_end / p_start) - 1.0) * 100.0 if p_start else 0.0
        max_up_pct = ((sub.max() / p_center) - 1.0) * 100.0 if p_center else 0.0
        max_dn_pct = ((sub.min() / p_center) - 1.0) * 100.0 if p_center else 0.0

        rows.append({
            "Anno": yr,
            "Data rif.": dates.iloc[pos].strftime("%Y-%m-%d"),
            f"Pre -{window_days}gg (%)": round(pre_pct, 2),
            f"Post +{window_days}gg (%)": round(post_pct, 2),
            f"Intorno ±{window_days}gg (%)": round(win_pct, 2),
            "Max up (%)": round(max_up_pct, 2),
            "Max down (%)": round(max_dn_pct, 2),
        })

    return pd.DataFrame(rows).sort_values("Anno", ascending=False)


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


def _format_fv_cell(col: str, val) -> str:
    if pd.isna(val):
        return "N/D"
    if col in ("Fair Value", "P/E", "P/E Settore", "P/B", "P/B Settore"):
        return f"{float(val):.2f}"
    if col == "Scost. FV (%)":
        return f"{float(val):+.2f}%"
    if col == "Valutazione":
        return (
            str(val)
            .replace("🟢 ", "")
            .replace("🟡 ", "")
            .replace("🔴 ", "")
            .replace("⚪ ", "")
        )
    return str(val)


def render_fv_table_with_header_help(
    section_key: str,
    selected_ticker: str,
    detail_row: pd.Series,
):
    """Tabella singola riga con icona circolare '?' cliccabile dentro l'intestazione di ogni colonna."""
    active_cols = [
        (col, label, desc)
        for col, label, desc in FV_COLUMN_SPECS
        if col in detail_row.index
    ]
    if not active_cols:
        return

    headers_html = []
    cells_html = []
    specs_dict = {}

    for col, label, desc in active_cols:
        val_str = _format_fv_cell(col, detail_row.get(col, np.nan))
        align = (
            "right"
            if col in ("Fair Value", "Scost. FV (%)", "P/E", "P/E Settore", "P/B", "P/B Settore")
            else "left"
        )
        headers_html.append(
            f'<th style="text-align:{align};">'
            f'<span class="th-wrap">'
            f'<span>{html.escape(label)}</span>'
            f'<button type="button" class="q-btn" data-col="{html.escape(col)}" title="Clicca per spiegazione">?</button>'
            f'</span></th>'
        )
        cells_html.append(
            f'<td style="text-align:{align};">{html.escape(val_str)}</td>'
        )
        specs_dict[col] = {"title": label, "val": val_str, "desc": desc}

    specs_js = json.dumps(specs_dict, ensure_ascii=False)

    widget_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
      * {{ box-sizing: border-box; font-family: "Source Sans Pro", -apple-system, BlinkMacSystemFont, sans-serif; }}
      body {{ margin: 0; padding: 0 0 6px 0; background: transparent; color: #e2e8f0; }}
      .tbl-wrap {{
        width: 100%;
        overflow-x: auto;
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 8px;
        background: rgba(15, 23, 42, 0.55);
      }}
      table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
      thead th {{
        padding: 9px 10px;
        font-weight: 600;
        color: #cbd5e1;
        background: rgba(30, 41, 59, 0.72);
        border-bottom: 1px solid rgba(148, 163, 184, 0.22);
        white-space: nowrap;
      }}
      .th-wrap {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
      }}
      .q-btn {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 16px;
        height: 16px;
        border-radius: 999px;
        border: 1px solid rgba(148, 163, 184, 0.65);
        background: transparent;
        color: #cbd5e1;
        font-size: 11px;
        font-weight: 700;
        line-height: 1;
        cursor: pointer;
        padding: 0;
        transition: all 0.15s ease;
      }}
      .q-btn:hover, .q-btn.active {{
        background: #3b82f6;
        border-color: #3b82f6;
        color: #ffffff;
      }}
      tbody td {{
        padding: 10px 10px;
        color: #f8fafc;
        white-space: nowrap;
      }}
      .help-box {{
        margin-top: 8px;
        padding: 10px 14px;
        border-radius: 8px;
        border: 1px solid rgba(59, 130, 246, 0.55);
        background: rgba(30, 58, 138, 0.35);
        color: #e0f2fe;
        font-size: 13px;
        line-height: 1.45;
        display: none;
      }}
      .help-box.open {{ display: block; }}
      .help-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 4px;
      }}
      .close-x {{
        background: none;
        border: none;
        color: #93c5fd;
        font-size: 16px;
        line-height: 1;
        cursor: pointer;
        padding: 0 4px;
      }}
    </style>
    </head>
    <body>
      <div id="root">
        <div class="tbl-wrap">
          <table>
            <thead><tr>{"".join(headers_html)}</tr></thead>
            <tbody><tr>{"".join(cells_html)}</tr></tbody>
          </table>
        </div>
        <div id="helpBox" class="help-box">
          <div class="help-top">
            <strong id="helpTitle"></strong>
            <button type="button" id="closeHelp" class="close-x" title="Chiudi">×</button>
          </div>
          <div id="helpText"></div>
        </div>
      </div>
      <script>
        const SPECS = {specs_js};
        let activeCol = null;
        const buttons = Array.from(document.querySelectorAll(".q-btn"));
        const box = document.getElementById("helpBox");
        const titleEl = document.getElementById("helpTitle");
        const textEl = document.getElementById("helpText");
        const closeBtn = document.getElementById("closeHelp");
        const rootEl = document.getElementById("root");

        function syncHeight() {{
          const h = Math.max(92, rootEl.scrollHeight + 12);
          window.parent.postMessage(
            {{ isStreamlitMessage: true, type: "streamlit:setFrameHeight", height: h }},
            "*"
          );
        }}

        function renderHelp(col) {{
          buttons.forEach(b => b.classList.toggle("active", b.dataset.col === col));
          if (!col || !SPECS[col]) {{
            box.classList.remove("open");
            activeCol = null;
            syncHeight();
            return;
          }}
          const s = SPECS[col];
          titleEl.textContent = s.title + " (" + s.val + ")";
          textEl.textContent = s.desc;
          box.classList.add("open");
          activeCol = col;
          syncHeight();
        }}

        buttons.forEach(btn => {{
          btn.addEventListener("click", () => {{
            const col = btn.dataset.col;
            renderHelp(activeCol === col ? null : col);
          }});
        }});

        closeBtn.addEventListener("click", () => renderHelp(null));
        if (window.ResizeObserver) {{
          new ResizeObserver(syncHeight).observe(rootEl);
        }}
        window.addEventListener("load", syncHeight);
        setTimeout(syncHeight, 100);
      </script>
    </body>
    </html>
    """
    components.html(widget_html, height=185, scrolling=False)


def render_valuation_box(
    section_key: str,
    selected_ticker: str,
    detail_row: pd.Series,
    context_df: pd.DataFrame | None = None,
    include_sp500_benchmark: bool = True,
):
    """Mostra Fair Value stimato, confronto P/E e P/B e tabella singola riga con '?' nell'header."""
    settore = str(detail_row.get("Settore", "N/D"))
    mercato = str(detail_row.get("Mercato", ""))
    fv = detail_row.get("Fair Value", np.nan)
    scost = detail_row.get("Scost. FV (%)", np.nan)
    val_label = _format_fv_cell("Valutazione", detail_row.get("Valutazione", "N/D"))
    pe = detail_row.get("P/E", np.nan)
    pe_sec = detail_row.get("P/E Settore", np.nan)
    pb = detail_row.get("P/B", np.nan)
    pb_sec = detail_row.get("P/B Settore", np.nan)
    source = str(detail_row.get("_Source", "none"))

    with st.expander(f"Fair Value & Settore ({settore}) — {val_label}", expanded=True):
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Valutazione", val_label)
        v2.metric(
            "Fair Value stimato",
            f"{float(fv):.2f}" if pd.notna(fv) else "N/D",
            f"{float(scost):+.2f}% vs prezzo" if pd.notna(scost) else None,
        )
        v3.metric(
            "P/E vs Settore",
            f"{float(pe):.2f}" if pd.notna(pe) else "N/D",
            f"Settore: {float(pe_sec):.2f}" if pd.notna(pe_sec) else None,
        )
        v4.metric(
            "P/B vs Settore",
            f"{float(pb):.2f}" if pd.notna(pb) else "N/D",
            f"Settore: {float(pb_sec):.2f}" if pd.notna(pb_sec) else None,
        )

        render_fv_table_with_header_help(
            section_key=section_key,
            selected_ticker=selected_ticker,
            detail_row=detail_row,
        )

        if mercato == "ETF":
            bench_note = "ETF esclusi dal confronto settoriale (Fair Value non applicabile)."
        elif mercato in ("FTSE MIB", "CAC 40"):
            bench_note = f"Mediane settoriali calcolate sull'intero indice {mercato} (cache 3h)."
        elif mercato == "S&P 500" and include_sp500_benchmark:
            bench_note = "Mediane settoriali calcolate sull'intero S&P 500 (cache 3h)."
        else:
            bench_note = "Mediane settoriali sul perimetro disponibile (benchmark S&P 500 disattivato)."

        if source == "live":
            src_note = "Fonte multipli: live Yahoo Finance."
        elif source == "misto":
            src_note = "Fonte multipli: live + integrazione CSV."
        elif source == "fallback_csv":
            src_note = "Fonte multipli: fallback CSV (Yahoo non disponibile o bloccato)."
        else:
            src_note = "Fonte multipli: non disponibile."

        st.caption(
            f"{bench_note} Soglie: ≤ -15% Sottovalutata, ≥ +15% Sopravvalutata. · {src_note}"
        )


def build_daily_returns_20d_df(price_df: pd.DataFrame, days: int = 20) -> pd.DataFrame:
    """Calcola i rendimenti giornalieri (%) delle ultime `days` sedute a partire dalla serie Close."""
    if price_df is None or price_df.empty or "Close" not in price_df.columns:
        return pd.DataFrame()
    df = price_df.sort_values("Data").drop_duplicates(subset=["Data"]).copy()
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Close"]).reset_index(drop=True)
    if len(df) < 2:
        return pd.DataFrame()
    df["Rend_pct"] = df["Close"].pct_change() * 100.0
    sub = df.dropna(subset=["Rend_pct"]).tail(days).copy()
    if sub.empty:
        return pd.DataFrame()
    dt_idx = pd.to_datetime(sub["Data"])
    sub["Data_str"] = dt_idx.dt.strftime("%Y-%m-%d")
    sub["Data_mmdd"] = dt_idx.dt.strftime("%m-%d")
    sub["Rend_pct"] = sub["Rend_pct"].round(2)
    sub["Rend_lbl"] = sub["Rend_pct"].apply(lambda v: f"{v:+.1f}%")
    return sub[["Data", "Data_str", "Data_mmdd", "Close", "Rend_pct", "Rend_lbl"]]


def render_daily_returns_20d_expander(section_key: str, selected_ticker: str, price_df: pd.DataFrame | None = None):
    """Mostra un expander chiuso di default con istogramma dei rendimenti giornalieri a 20 sedute."""
    with st.expander("Rendimenti giornalieri (ultime 20 sedute)", expanded=False):
        hist_df = price_df if price_df is not None else fetch_price_history(selected_ticker, "6mo")
        ret_df = build_daily_returns_20d_df(hist_df, days=20)
        if ret_df.empty:
            st.info("Storico insufficiente per calcolare i rendimenti giornalieri a 20 sedute.")
            return

        vals = ret_df["Rend_pct"]
        pos_days = int((vals > 0).sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ultimo giorno", f"{float(vals.iloc[-1]):+.2f}%")
        m2.metric("Media 20gg", f"{float(vals.mean()):+.2f}%")
        m3.metric("Giorni positivi", f"{pos_days}/{len(vals)}")
        m4.metric("Range min / max", f"{float(vals.min()):+.2f}% / {float(vals.max()):+.2f}%")

        mean_20d = float(vals.mean())
        max_abs = max(1.0, float(vals.abs().max()) * 1.25)
        y_scale = alt.Scale(domain=[-max_abs, max_abs], nice=True)

        first_mmdd = str(ret_df["Data_mmdd"].iloc[0])
        last_mmdd = str(ret_df["Data_mmdd"].iloc[-1])
        edge_labels = [first_mmdd] if first_mmdd == last_mmdd else [first_mmdd, last_mmdd]

        x_enc = alt.X(
            "Data_mmdd:N",
            sort=None,
            title=f"Sedute ({first_mmdd} — {last_mmdd})",
            scale=alt.Scale(paddingInner=0.32, paddingOuter=0.15),
            axis=alt.Axis(
                values=edge_labels,
                labelAngle=0,
                labelColor="#94a3b8",
                ticks=False,
                grid=False,
            ),
        )
        y_enc = alt.Y(
            "Rend_pct:Q",
            title="Rendimento giornaliero (%)",
            scale=y_scale,
            axis=alt.Axis(grid=True, gridOpacity=0.16),
        )

        bars = (
            alt.Chart(ret_df)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, opacity=0.92)
            .encode(
                x=x_enc,
                y=y_enc,
                color=alt.condition(
                    alt.datum.Rend_pct >= 0,
                    alt.value("#16a34a"),
                    alt.value("#dc2626"),
                ),
                tooltip=[
                    alt.Tooltip("Data_str:N", title="Data"),
                    alt.Tooltip("Close:Q", title="Chiusura", format=".2f"),
                    alt.Tooltip("Rend_pct:Q", title="Rend. (%)", format="+.2f"),
                ],
            )
        )

        zero_line = (
            alt.Chart(pd.DataFrame({"y": [0.0]}))
            .mark_rule(strokeDash=[4, 4], color="#9ca3af")
            .encode(y=alt.Y("y:Q", scale=y_scale))
        )
        mean_line = (
            alt.Chart(pd.DataFrame({"y": [mean_20d]}))
            .mark_rule(strokeDash=[2, 3], strokeWidth=1.5, color="#60a5fa")
            .encode(y=alt.Y("y:Q", scale=y_scale))
        )

        chart_20d = (
            alt.layer(bars, zero_line, mean_line)
            .resolve_scale(y="shared")
            .properties(
                height=360,
                title=f"{selected_ticker} — Rendimenti giornalieri (%) ultime {len(ret_df)} sedute (media {mean_20d:+.2f}%)",
            )
        )
        st.altair_chart(chart_20d, width="stretch")
        st.caption(
            f"Finestra {ret_df['Data_str'].iloc[0]} → {ret_df['Data_str'].iloc[-1]} · "
            "Linea blu tratteggiata: media 20gg · Data completa nel tooltip."
        )


def render_price_and_analogs_detail(
    section_key: str,
    selected_ticker: str,
    detail_row: pd.Series,
    horizon_days: int,
    target_ret_pct: float,
    show_portfolio_checkbox: bool = True,
    context_df: pd.DataFrame | None = None,
    include_sp500_benchmark: bool = True,
):
    """Renderizza grafico prezzo ad area con linea Fair Value, spunta portafoglio, analoghi storici e stagionalità ±15gg."""
    analog_df = detail_row["Analoghi"] if "Analoghi" in detail_row else None
    ret_col = detail_row.get("ret_col_label", f"Rend. {horizon_days}gg (%)")

    range_col = st.radio(
        "Orizzonte grafico prezzo",
        options=["6 mesi", "1 anno", "2 anni", "5 anni"],
        horizontal=True,
        key=f"{section_key}_price_range",
    )

    price_df = fetch_price_history(selected_ticker, PRICE_RANGE_MAP[range_col])
    if not price_df.empty:
        price_df = price_df.sort_values("Data").drop_duplicates(subset=["Data"]).copy()

        start_p = float(price_df["Close"].iloc[0])
        end_p = float(price_df["Close"].iloc[-1])
        min_p = float(price_df["Close"].min())
        max_p = float(price_df["Close"].max())
        var_pct = ((end_p / start_p) - 1.0) * 100.0 if start_p else 0.0

        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric(f"Variazione ({range_col})", f"{var_pct:+.2f}%")
        pm2.metric("Ultimo prezzo", f"{end_p:.2f}")
        pm3.metric(f"Minimo {range_col}", f"{min_p:.2f}")
        pm4.metric(f"Massimo {range_col}", f"{max_p:.2f}")

        st.caption(f"{selected_ticker} — Andamento prezzo ({range_col})")

        y_vals = price_df["Close"].astype(float)
        fv_val = detail_row.get("Fair Value", np.nan)
        has_fv = pd.notna(fv_val) and float(fv_val) > 0

        y_min_p = float(min(y_vals.min(), float(fv_val))) if has_fv else float(y_vals.min())
        y_max_p = float(max(y_vals.max(), float(fv_val))) if has_fv else float(y_vals.max())
        pad_p = max((y_max_p - y_min_p) * 0.08, 0.01)
        y_scale_p = alt.Scale(domain=[max(0.0, y_min_p - pad_p), y_max_p + pad_p])

        base_price = alt.Chart(price_df).encode(
            x=alt.X("Data:T", title="Data"),
            y=alt.Y("Close:Q", title="Prezzo", scale=y_scale_p),
            tooltip=[
                alt.Tooltip("Data:T", title="Data"),
                alt.Tooltip("Close:Q", title="Prezzo", format=".2f"),
            ],
        )

        area_layer = base_price.mark_area(
            line={"color": "#3b82f6", "strokeWidth": 2},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(59, 130, 246, 0.35)", offset=0),
                    alt.GradientStop(color="rgba(59, 130, 246, 0.02)", offset=1),
                ],
                x1=1, x2=1, y1=1, y2=0,
            ),
        )

        layers = [area_layer]
        if has_fv:
            fv_float = float(fv_val)
            fv_df = pd.DataFrame({"y": [fv_float], "label": [f"FV {fv_float:.2f}"]})
            fv_line = (
                alt.Chart(fv_df)
                .mark_rule(strokeDash=[5, 4], strokeWidth=1.8, color="#22c55e")
                .encode(y=alt.Y("y:Q", scale=y_scale_p), tooltip="label:N")
            )
            fv_text = (
                alt.Chart(fv_df)
                .mark_text(align="left", dx=6, dy=-6, color="#4ade80", fontSize=11, fontWeight="bold")
                .encode(y=alt.Y("y:Q", scale=y_scale_p), text="label:N")
            )
            layers.extend([fv_line, fv_text])

        price_chart = alt.layer(*layers).resolve_scale(y="shared").properties(height=280)
        st.altair_chart(
            price_chart,
            width="stretch",
            key=f"{section_key}_price_chart_{selected_ticker}_{range_col}",
        )
        st.caption(f"Prezzo iniziale periodo: {start_p:.2f}")
    else:
        st.info("Serie storica del prezzo non disponibile per l'intervallo selezionato.")

    hist_6mo_df = (
        price_df
        if (range_col == "6 mesi" and not price_df.empty)
        else fetch_price_history(selected_ticker, "6mo")
    )
    render_structure_signal_box(
        section_key=section_key,
        selected_ticker=selected_ticker,
        price_df=hist_6mo_df,
        detail_row=detail_row,
    )

    render_valuation_box(
        section_key=section_key,
        selected_ticker=selected_ticker,
        detail_row=detail_row,
        context_df=context_df,
        include_sp500_benchmark=include_sp500_benchmark,
    )

    render_financial_events_box(selected_ticker)

    render_daily_returns_20d_expander(
        section_key=section_key,
        selected_ticker=selected_ticker,
        price_df=hist_6mo_df,
    )

    with st.expander("Analoghi storici", expanded=False):
        c1, c2 = st.columns([2, 1])

        with c1:
            if (
                isinstance(analog_df, pd.DataFrame)
                and not analog_df.empty
                and {"Data", ret_col}.issubset(analog_df.columns)
            ):
                plot_df = analog_df.copy()
                plot_df["Data_str"] = plot_df["Data"].astype(str)
                rend_clean = (
                    plot_df[ret_col]
                    .astype(str)
                    .str.replace("%", "", regex=False)
                    .str.replace(",", ".", regex=False)
                    .str.strip()
                )
                plot_df["Rend_num"] = pd.to_numeric(rend_clean, errors="coerce")
                plot_df = plot_df.dropna(subset=["Rend_num"])

                plot_df["Esito"] = plot_df["Rend_num"].apply(
                    lambda x: f"Target (>= +{target_ret_pct:.1f}%)"
                    if x >= target_ret_pct
                    else ("Positivo (0%..target)" if x >= 0 else "Negativo (< 0%)")
                )

                y_min = min(-5.0, float(plot_df["Rend_num"].min()) * 1.1)
                y_max = max(target_ret_pct + 2.0, float(plot_df["Rend_num"].max()) * 1.1)

                bars = (
                    alt.Chart(plot_df)
                    .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X(
                            "Data_str:N",
                            sort=None,
                            title="Data episodio storico",
                            axis=alt.Axis(labelAngle=-35),
                        ),
                        y=alt.Y(
                            "Rend_num:Q",
                            title=f"Rendimento a {horizon_days} sedute (%)",
                            scale=alt.Scale(domain=[y_min, y_max]),
                        ),
                        color=alt.Color(
                            "Esito:N",
                            title="Fascia rendimento",
                            scale=alt.Scale(
                                domain=[
                                    f"Target (>= +{target_ret_pct:.1f}%)",
                                    "Positivo (0%..target)",
                                    "Negativo (< 0%)",
                                ],
                                range=["#16a34a", "#3b82f6", "#dc2626"],
                            ),
                        ),
                        tooltip=[
                            alt.Tooltip("Data_str:N", title="Data"),
                            alt.Tooltip("Rend_num:Q", title=ret_col, format="+.2f"),
                            alt.Tooltip("Esito:N", title="Fascia"),
                        ],
                    )
                )

                zero_line = (
                    alt.Chart(pd.DataFrame({"y": [0.0]}))
                    .mark_rule(strokeDash=[4, 4], color="#9ca3af")
                    .encode(y="y:Q")
                )
                target_line = (
                    alt.Chart(pd.DataFrame({"y": [target_ret_pct]}))
                    .mark_rule(strokeDash=[2, 2], color="#22c55e")
                    .encode(y="y:Q")
                )

                chart = (bars + zero_line + target_line).properties(
                    height=340,
                    title=f"{selected_ticker} — Finestra analoghi {horizon_days}gg (top {len(plot_df)} episodi)",
                )
                st.altair_chart(chart, width="stretch")
            else:
                st.info("Nessun dettaglio analoghi disponibile per questo strumento.")

        with c2:
            if isinstance(analog_df, pd.DataFrame) and not analog_df.empty:
                table_analog = analog_df.copy()
                if ret_col in table_analog.columns:
                    sort_num = pd.to_numeric(
                        table_analog[ret_col]
                        .astype(str)
                        .str.replace("%", "", regex=False)
                        .str.replace(",", ".", regex=False)
                        .str.strip(),
                        errors="coerce",
                    )
                    table_analog = (
                        table_analog.assign(_sort_ret=sort_num)
                        .sort_values("_sort_ret", ascending=False, na_position="last")
                        .drop(columns=["_sort_ret"])
                    )
                analog_col_cfg = {}
                if ret_col in table_analog.columns:
                    analog_col_cfg[ret_col] = st.column_config.NumberColumn(
                        ret_col, format="%+.2f%%"
                    )
                st.dataframe(
                    table_analog,
                    column_config=analog_col_cfg,
                    width="stretch",
                    hide_index=True,
                    height=340,
                )

    with st.expander("Stagionalità storica (±15 sedute intorno alla data odierna)", expanded=True):
        seasonal_df = fetch_seasonal_history(selected_ticker, period="10y")
        win_table = build_seasonal_window_table(seasonal_df, window_days=15)

        if not win_table.empty:
            m1, m2, m3 = st.columns(3)
            m1.metric("Media ±15gg", f"{win_table['Intorno ±15gg (%)'].mean():+.2f}%")
            m2.metric("Mediana ±15gg", f"{win_table['Intorno ±15gg (%)'].median():+.2f}%")
            pos_rate = (win_table["Intorno ±15gg (%)"] > 0).mean() * 100.0
            m3.metric("Anni positivi", f"{pos_rate:.0f}%")

            sc1, sc2 = st.columns([1.4, 1.6])
            with sc1:
                chart_df = win_table.sort_values("Anno", ascending=True).copy()
                chart_df["Anno_str"] = chart_df["Anno"].astype(str)
                col_win = "Intorno ±15gg (%)"
                s_chart = (
                    alt.Chart(chart_df)
                    .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X("Anno_str:N", sort=None, title="Anno"),
                        y=alt.Y(f"{col_win}:Q", title="Variazione ±15gg (%)"),
                        color=alt.condition(
                            alt.datum[col_win] >= 0,
                            alt.value("#16a34a"),
                            alt.value("#dc2626"),
                        ),
                        tooltip=[
                            alt.Tooltip("Anno_str:N", title="Anno"),
                            alt.Tooltip("Data rif.:N", title="Data rif."),
                            alt.Tooltip("Pre -15gg (%):Q", format="+.2f"),
                            alt.Tooltip("Post +15gg (%):Q", format="+.2f"),
                            alt.Tooltip(f"{col_win}:Q", format="+.2f"),
                        ],
                    )
                    .properties(height=280, title=f"{selected_ticker} — Stagionalità ±15gg per anno")
                )
                zero_s = (
                    alt.Chart(pd.DataFrame({"y": [0.0]}))
                    .mark_rule(strokeDash=[4, 4], color="#9ca3af")
                    .encode(y="y:Q")
                )
                st.altair_chart(s_chart + zero_s, width="stretch")

            with sc2:
                st.dataframe(
                    win_table,
                    column_config={
                        "Pre -15gg (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                        "Post +15gg (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                        "Intorno ±15gg (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                        "Max up (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                        "Max down (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    },
                    width="stretch",
                    hide_index=True,
                    height=280,
                )
        else:
            st.info("Storico insufficiente per calcolare la finestra stagionale di ±15 sedute.")


def _apply_filter_preset(
    section_key: str,
    mercati_disponibili: list[str],
    preset: str,
) -> None:
    st.session_state[f"{section_key}_flt_merc"] = list(mercati_disponibili)
    st.session_state[f"{section_key}_flt_val"] = [
        "Sottovalutata", "In linea", "Sopravvalutata", "N/D"
    ]
    st.session_state[f"{section_key}_search_txt"] = ""

    if preset == "conservativo":
        st.session_state[f"{section_key}_flt_sintesi"] = ["Favorevole"]
        st.session_state[f"{section_key}_flt_qual"] = ["Alta"]
        st.session_state[f"{section_key}_flt_risk"] = ["Basso"]
        st.session_state[f"{section_key}_min_prob"] = 30
        st.session_state[f"{section_key}_max_dist"] = 2.0
        st.session_state[f"{section_key}_min_p10"] = -15
    elif preset == "tutti":
        st.session_state[f"{section_key}_flt_sintesi"] = ["Favorevole", "Da valutare", "Cautela"]
        st.session_state[f"{section_key}_flt_qual"] = ["Alta", "Media", "Bassa"]
        st.session_state[f"{section_key}_flt_risk"] = ["Basso", "Medio", "Alto"]
        st.session_state[f"{section_key}_min_prob"] = 0
        st.session_state[f"{section_key}_max_dist"] = 5.0
        st.session_state[f"{section_key}_min_p10"] = -50
    else:  # default
        st.session_state[f"{section_key}_flt_sintesi"] = ["Favorevole", "Da valutare"]
        st.session_state[f"{section_key}_flt_qual"] = ["Alta", "Media"]
        st.session_state[f"{section_key}_flt_risk"] = ["Basso", "Medio"]
        st.session_state[f"{section_key}_min_prob"] = 0
        st.session_state[f"{section_key}_max_dist"] = 2.0
        st.session_state[f"{section_key}_min_p10"] = -40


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
    """Renderizza una scheda completa (Azioni o ETF)."""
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
                mercati_selezionati = st.multiselect(
                    "Paniere / Mercato",
                    options=OPZIONI_MERCATI,
                    default=["FTSE MIB Completo (40 titoli .MI)"],
                    key=f"{section_key}_markets",
                    help="Puoi combinare più panieri (es. FTSE MIB + CAC 40 + S&P 500) o caricare una lista personalizzata.",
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
            horizon_opts = [5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 250]
            h_default = max(5, min(250, round(default_horizon / 5) * 5))
            if h_default not in horizon_opts:
                h_default = min(horizon_opts, key=lambda x: abs(x - h_default))
            horizon_days = st.selectbox(
                "Periodo (giorni)",
                options=horizon_opts,
                index=horizon_opts.index(h_default),
                format_func=lambda x: f"{x} gg",
                key=f"{section_key}_horizon",
                help="Orizzonte temporale futuro in sedute di borsa su cui vengono misurati i rendimenti degli analoghi.",
            )

        with p_col3:
            target_opts = [1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0]
            t_default = float(default_target_ret)
            if t_default not in target_opts:
                t_default = min(target_opts, key=lambda x: abs(x - t_default))
            target_ret_pct = st.selectbox(
                "Rendimento atteso (+%)",
                options=target_opts,
                index=target_opts.index(t_default),
                format_func=lambda x: f"+{x:.0f}%" if float(x).is_integer() else f"+{x:.1f}%",
                key=f"{section_key}_target_ret",
                help="Soglia minima di rendimento futuro per considerare 'centrato' il target in ciascun episodio storico.",
            )

        with p_col4:
            period_opts = ["1y", "2y", "3y", "5y", "10y"]
            p_idx = period_opts.index(default_period) if default_period in period_opts else 3
            period = st.selectbox(
                "Storico",
                options=period_opts,
                index=p_idx,
                key=f"{section_key}_period",
                help="Finestra storica scaricata: più è ampia, più episodi diversi entrano nel confronto.",
            )

        with p_col5:
            k_opts = [10, 15, 20, 25, 30, 40, 50, 60]
            k_neighbors = st.selectbox(
                "Analoghi (k)",
                options=k_opts,
                index=k_opts.index(30),
                key=f"{section_key}_k",
                help="Numero di episodi passati più simili (kNN): valori più bassi sono più locali, valori più alti stabilizzano le medie.",
            )

        uploaded_tickers: list[str] = []
        if allow_market_baskets and "Personalizzata / Carica File" in mercati_selezionati:
            uploaded_file = st.file_uploader(
                "Carica file .txt o .csv con i ticker",
                type=["txt", "csv"],
                key=f"{section_key}_uploader",
            )
            if uploaded_file is not None:
                content = uploaded_file.read().decode("utf-8", errors="ignore")
                uploaded_tickers = parse_tickers(content)
                st.caption(f"Caricati {len(uploaded_tickers)} ticker dal file.")

        if allow_market_baskets:
            combined_tickers: list[str] = []
            seen_tickers: set[str] = set()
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

        tickers_key = f"{section_key}_tickers_text"
        sig_key = f"{section_key}_base_sig"
        base_sig = tuple(base_list)

        if st.session_state.get(sig_key) != base_sig:
            st.session_state[sig_key] = base_sig
            st.session_state[tickers_key] = ", ".join(base_list)

        with st.expander(f"Ticker ({len(base_list)} disponibili)", expanded=False):
            tickers_text = st.text_area(
                "Elenco ticker",
                height=44,
                label_visibility="collapsed",
                key=tickers_key,
                help="Si aggiorna automaticamente al cambio paniere; puoi anche modificarlo o ridurlo a mano prima di avviare l'analisi.",
            )

        sp500_bench_key = f"{section_key}_sp500_bench"
        include_sp500_bench = True
        if allow_market_baskets:
            include_sp500_bench = st.checkbox(
                "Benchmark Fair Value su intero S&P 500 (500 titoli, cache 3h)",
                value=False,
                key=sp500_bench_key,
                help="FTSE MIB, CAC 40 e S&P 500 usano l'intero indice. Deseleziona solo se vuoi usare il sottoinsieme corrente per l'S&P 500.",
            )

        run_btn = st.button(
            "Avvia analisi",
            type="primary",
            width="stretch",
            key=f"{section_key}_run_btn",
        )

    if run_btn:
        parsed = tuple(parse_tickers(tickers_text))
        st.session_state[state_key] = {
            "tickers": parsed,
            "period": period,
            "k": k_neighbors,
            "horizon": horizon_days,
            "target_ret": target_ret_pct,
            "sp500_bench": bool(include_sp500_bench),
        }

    if state_key in st.session_state and st.session_state[state_key]["tickers"]:
        cfg = st.session_state[state_key]
        raw_results = run_full_scan(
            cfg["tickers"],
            cfg["period"],
            cfg["k"],
            cfg["horizon"],
            cfg["target_ret"],
            default_category,
        )

        if not raw_results:
            st.warning("Nessun risultato valido trovato per i ticker e il periodo selezionati.")
            return

        df_res = ensure_result_schema(pd.DataFrame(raw_results))
        sp500_bench_active = bool(cfg.get("sp500_bench", True))
        df_res = enrich_with_fair_value(
            df_res,
            include_sp500_benchmark=sp500_bench_active,
        )

        h_active = int(cfg["horizon"])
        t_active = float(cfg["target_ret"])

        prob_col = f"Prob. >= +{t_active:.1f}% ({h_active}gg)"
        mean_col = f"Rend. Medio {h_active}gg"
        med_col = f"Rend. Mediano {h_active}gg"
        p10_col = f"Rischio P10 {h_active}gg"

        df_res[prob_col] = (
            df_res["Prob. Target"]
            if "Prob. Target" in df_res.columns
            else df_res.get("Prob. >= +10%", 0.0)
        )
        df_res[mean_col] = (
            df_res["Rend. Medio"]
            if "Rend. Medio" in df_res.columns
            else df_res.get("Rend. Medio 15gg", 0.0)
        )
        df_res[med_col] = (
            df_res["Rend. Mediano"]
            if "Rend. Mediano" in df_res.columns
            else df_res.get("Rend. Mediano 15gg", 0.0)
        )
        df_res[p10_col] = df_res["Rischio P10"]

        mercati_disponibili = sorted(df_res["Mercato"].unique().tolist())
        merc_flt_key = f"{section_key}_flt_merc"
        merc_sig_key = f"{section_key}_flt_merc_sig"
        merc_sig = tuple(mercati_disponibili)

        if st.session_state.get(merc_sig_key) != merc_sig:
            st.session_state[merc_sig_key] = merc_sig
            st.session_state[merc_flt_key] = mercati_disponibili

        flt_defaults = {
            f"{section_key}_flt_sintesi": ["Favorevole", "Da valutare"],
            f"{section_key}_flt_qual": ["Alta", "Media"],
            f"{section_key}_flt_risk": ["Basso", "Medio"],
            f"{section_key}_flt_val": ["Sottovalutata", "In linea", "Sopravvalutata", "N/D"],
            f"{section_key}_min_prob": 0,
            f"{section_key}_max_dist": 2.0,
            f"{section_key}_min_p10": -40,
            f"{section_key}_search_txt": "",
        }
        for k_def, v_def in flt_defaults.items():
            if k_def not in st.session_state:
                st.session_state[k_def] = v_def

        _sint_cur = st.session_state[f"{section_key}_flt_sintesi"]
        _qual_cur = st.session_state[f"{section_key}_flt_qual"]
        _risk_cur = st.session_state[f"{section_key}_flt_risk"]
        _val_cur = st.session_state[f"{section_key}_flt_val"]
        _prob_cur = st.session_state[f"{section_key}_min_prob"]
        _dist_cur = st.session_state[f"{section_key}_max_dist"]
        _p10_cur = st.session_state[f"{section_key}_min_p10"]
        _merc_cur = st.session_state[merc_flt_key]

        _pre_mask = (
            df_res["Mercato"].isin(_merc_cur)
            & df_res["Sintesi"].isin(_sint_cur)
            & df_res["Qualità Match"].isin(_qual_cur)
            & df_res["Profilo Rischio"].isin(_risk_cur)
            & df_res["Valutazione"].isin(_val_cur)
            & (df_res[prob_col] >= _prob_cur)
            & (df_res["Dist. Media"] <= _dist_cur)
            & (df_res["Rischio P10"] >= _p10_cur)
        )
        _pre_count = int(_pre_mask.sum())

        expander_flt_title = (
            f"Filtri risultati ({_pre_count}/{len(df_res)} titoli · Dist ≤ {_dist_cur:.1f})"
        )
        with st.expander(expander_flt_title, expanded=False):
            st.caption("Preset rapidi oppure personalizza i singoli filtri qui sotto.")
            custom_open_key = f"{section_key}_show_custom_sliders"
            if custom_open_key not in st.session_state:
                st.session_state[custom_open_key] = False

            pr1, pr2, pr3, pr4 = st.columns([1.2, 1.2, 1.2, 1.2])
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
            with pr4:
                btn_type = "primary" if st.session_state[custom_open_key] else "secondary"
                if st.button(
                    "Personalizza",
                    type=btn_type,
                    width="stretch",
                    key=f"{section_key}_preset_custom",
                    help="Mostra o nascondi tutti i filtri personalizzabili (Mercato, Sintesi, Qualità Match, Profilo Rischio, Valutazione FV e cursori).", 
                ):
                    st.session_state[custom_open_key] = not st.session_state[custom_open_key]
                    st.rerun()

            qualita_disponibili = ["Alta", "Media", "Bassa"]
            rischio_disponibili = ["Basso", "Medio", "Alto"]
            sintesi_disponibili = ["Favorevole", "Da valutare", "Cautela"]
            val_disponibili = ["Sottovalutata", "In linea", "Sopravvalutata", "N/D"]

            if st.session_state[custom_open_key]:
                f_top1, f_top2, f_top3, f_top4, f_top5 = st.columns([1, 1, 1, 1, 1])
                with f_top1:
                    filtro_mercati = st.multiselect(
                        "Mercato",
                        options=mercati_disponibili,
                        key=merc_flt_key,
                        help="Filtra per paniere o listino di provenienza (es. FTSE MIB, CAC 40, S&P 500).",
                    )
                with f_top2:
                    filtro_sintesi = st.multiselect(
                        "Sintesi",
                        options=sintesi_disponibili,
                        key=f"{section_key}_flt_sintesi",
                    )
                with f_top3:
                    filtro_qualita = st.multiselect(
                        "Qualità Match",
                        options=qualita_disponibili,
                        key=f"{section_key}_flt_qual",
                    )
                with f_top4:
                    filtro_rischio = st.multiselect(
                        "Profilo Rischio",
                        options=rischio_disponibili,
                        key=f"{section_key}_flt_risk",
                    )
                with f_top5:
                    filtro_val = st.multiselect(
                        "Valutazione FV",
                        options=val_disponibili,
                        key=f"{section_key}_flt_val",
                    )

                f_bot1, f_bot2, f_bot3 = st.columns([1, 1, 1])
                with f_bot1:
                    min_prob = st.slider(
                        f"Prob. minima >= +{t_active:.1f}% (%)",
                        0, 90, step=5,
                        key=f"{section_key}_min_prob",
                    )
                with f_bot2:
                    max_dist = st.slider(
                        "Dist. Media massima",
                        0.5, 5.0, step=0.1,
                        key=f"{section_key}_max_dist",
                    )
                with f_bot3:
                    min_p10 = st.slider(
                        "Rischio P10 minimo (%)",
                        -50, 0, step=2,
                        key=f"{section_key}_min_p10",
                    )
            else:
                filtro_mercati = st.session_state[merc_flt_key]
                filtro_sintesi = st.session_state[f"{section_key}_flt_sintesi"]
                filtro_qualita = st.session_state[f"{section_key}_flt_qual"]
                filtro_rischio = st.session_state[f"{section_key}_flt_risk"]
                filtro_val = st.session_state[f"{section_key}_flt_val"]
                min_prob = st.session_state[f"{section_key}_min_prob"]
                max_dist = st.session_state[f"{section_key}_max_dist"]
                min_p10 = st.session_state[f"{section_key}_min_p10"]

        search_col1, search_col2 = st.columns([2.5, 1.5])
        with search_col1:
            search_query = st.text_input(
                "Cerca ticker o azienda",
                placeholder="es. ENI, banca, AAPL...",
                key=f"{section_key}_search_txt",
                label_visibility="collapsed",
            ).strip().lower()

        mask = (
            df_res["Mercato"].isin(filtro_mercati)
            & df_res["Sintesi"].isin(filtro_sintesi)
            & df_res["Qualità Match"].isin(filtro_qualita)
            & df_res["Profilo Rischio"].isin(filtro_rischio)
            & df_res["Valutazione"].isin(filtro_val)
            & (df_res[prob_col] >= min_prob)
            & (df_res["Dist. Media"] <= max_dist)
            & (df_res["Rischio P10"] >= min_p10)
        )

        if search_query:
            search_mask = (
                df_res["Ticker"].astype(str).str.lower().str.contains(search_query, na=False)
                | df_res["Azienda"].astype(str).str.lower().str.contains(search_query, na=False)
            )
            mask = mask & search_mask

        df_filtered = (
            df_res[mask]
            .sort_values(
                by=[prob_col, med_col],
                ascending=[False, False],
            )
            .reset_index(drop=True)
        )

        col1, col2, col3 = st.columns(3)
        col1.metric("Strumenti analizzati", len(df_res))
        col2.metric("Strumenti dopo i filtri", len(df_filtered))
        top_ticker = df_filtered.iloc[0]["Ticker"] if not df_filtered.empty else "—"
        top_prob = f"{df_filtered.iloc[0][prob_col]}%" if not df_filtered.empty else "—"
        col3.metric("Miglior opportunità", top_ticker, top_prob)

        cols_display = [
            "Ticker",
            "Azienda",
            "Mercato",
            "Sintesi",
            "Profilo Rischio",
            "Qualità Match",
            "Prezzo",
            prob_col,
            mean_col,
            med_col,
            p10_col,
            "Dist. Media",
        ]

        column_config = {
            "Ticker": st.column_config.TextColumn("Ticker", width="small"),
            "Azienda": st.column_config.TextColumn("Nome / Azienda", width="medium"),
            "Mercato": st.column_config.TextColumn("Mercato", width="small"),
            "Sintesi": st.column_config.TextColumn("Sintesi", width="small"),
            "Profilo Rischio": st.column_config.TextColumn("Rischio", width="small"),
            "Qualità Match": st.column_config.TextColumn("Match", width="small"),
            "Prezzo": st.column_config.NumberColumn("Prezzo", format="%.2f"),
            prob_col: st.column_config.ProgressColumn(
                prob_col,
                help=f"Frequenza storica di rendimenti >= +{t_active:.1f}% dopo {h_active} sedute",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            ),
            mean_col: st.column_config.NumberColumn(mean_col, format="%+.2f%%"),
            med_col: st.column_config.NumberColumn(med_col, format="%+.2f%%"),
            p10_col: st.column_config.NumberColumn(p10_col, format="%+.2f%%"),
            "Dist. Media": st.column_config.NumberColumn("Dist. Media", format="%.2f"),
        }

        df_view = df_filtered[cols_display].copy()
        df_view["Sintesi"] = df_view["Sintesi"].map(SINTESI_BADGE_MAP).fillna(df_view["Sintesi"])
        df_view["Profilo Rischio"] = df_view["Profilo Rischio"].map(RISK_BADGE_MAP).fillna(df_view["Profilo Rischio"])
        df_view["Qualità Match"] = df_view["Qualità Match"].map(RISK_BADGE_MAP).fillna(df_view["Qualità Match"])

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

        styled_view = df_view.style.map(
            _color_signed,
            subset=[mean_col, med_col, p10_col],
        )

        event = st.dataframe(
            styled_view,
            column_config=column_config,
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"{section_key}_table_sel",
        )

        if not df_filtered.empty:
            nav_idx_key = f"{section_key}_nav_idx"
            last_tbl_sel_key = f"{section_key}_last_tbl_sel"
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
            selected_ticker = str(detail_row["Ticker"])

            title_col, pf_col = st.columns([2.2, 7.8], vertical_alignment="center")
            with title_col:
                st.markdown(
                    "<h3 style='margin:0;padding:0;white-space:nowrap;'>Dettaglio Titolo</h3>",
                    unsafe_allow_html=True,
                )
            with pf_col:
                sell_set_hdr = set(get_sell_watchlist())
                cb_hdr_key = f"{section_key}_in_portfolio_{selected_ticker}"
                last_hdr_key = f"{section_key}_last_ticker"
                if st.session_state.get(last_hdr_key) != selected_ticker or cb_hdr_key not in st.session_state:
                    st.session_state[last_hdr_key] = selected_ticker
                    st.session_state[cb_hdr_key] = selected_ticker in sell_set_hdr
                in_pf_now = selected_ticker.upper() in set(get_sell_watchlist())
                star_char = "★" if in_pf_now else "☆"
                star_text = "nei preferiti" if in_pf_now else "aggiungi"
                star_help = (
                    "Rimuovi dai preferiti (portafoglio)"
                    if in_pf_now
                    else "Aggiungi ai preferiti (portafoglio)"
                )
                btn_col_star, btn_col_lbl = st.columns([0.55, 7.25], vertical_alignment="center")
                with btn_col_star:
                    star_clicked = st.button(
                        star_char,
                        key=f"{section_key}_star_btn_{selected_ticker}",
                        type="tertiary",
                        help=star_help,
                    )
                with btn_col_lbl:
                    st.markdown(
                        f"<span style='color:#cbd5e1;font-size:1.05rem;font-weight:600;white-space:nowrap;'>{star_text}</span>",
                        unsafe_allow_html=True,
                    )
                if star_clicked:
                    if in_pf_now:
                        remove_from_sell_watchlist(selected_ticker)
                    else:
                        add_to_sell_watchlist(selected_ticker)
                    st.rerun()

            nav_prev, nav_sel, nav_next = st.columns([1, 2.6, 1])
            with nav_prev:
                if st.button(
                    "← Precedente",
                    disabled=selected_idx <= 0,
                    width="stretch",
                    key=f"{section_key}_prev_btn",
                ):
                    st.session_state[nav_idx_key] = selected_idx - 1
                    st.rerun()

            with nav_sel:
                options_labels = [
                    f"{i + 1}. {r['Ticker']} — {r['Azienda']}"
                    for i, r in df_filtered.iterrows()
                ]
                chosen_label = st.selectbox(
                    "Vai al titolo",
                    options=options_labels,
                    index=selected_idx,
                    label_visibility="collapsed",
                    key=f"{section_key}_nav_selectbox_{selected_idx}",
                )
                chosen_idx = options_labels.index(chosen_label)
                if chosen_idx != selected_idx:
                    st.session_state[nav_idx_key] = chosen_idx
                    st.rerun()

            with nav_next:
                if st.button(
                    "Successivo →",
                    disabled=selected_idx >= len(df_filtered) - 1,
                    width="stretch",
                    key=f"{section_key}_next_btn",
                ):
                    st.session_state[nav_idx_key] = selected_idx + 1
                    st.rerun()

            st.caption(
                f"Titolo selezionato: **{selected_ticker}** — {detail_row.get('Azienda', '')} "
                f"({selected_idx + 1} di {len(df_filtered)})"
            )

            render_price_and_analogs_detail(
                section_key=section_key,
                selected_ticker=selected_ticker,
                detail_row=detail_row,
                horizon_days=h_active,
                target_ret_pct=t_active,
                show_portfolio_checkbox=True,
                context_df=df_res,
                include_sp500_benchmark=sp500_bench_active,
            )
        else:
            st.info("Nessun risultato soddisfa i filtri attivi.")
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


def compute_hybrid_bias(
    row: pd.Series,
    structure: str,
    data_ok: bool = True,
) -> tuple[str, str, str]:
    """
    Punto 1 + Punto 3:
    Combina il bias kNN con la struttura tecnica 60gg (Bias ibrido) e restituisce
    (bias_ibrido, allineamento_esplicito, nota_regime).
    """
    knn_bias = _bias_label(row)
    if not data_ok:
        return ("Neutro", "Da verificare", "Dati tecnici 60gg non disponibili")

    if knn_bias == "Rialzista" and structure == "Rialzista":
        return ("Rialzista", "Confermato", "kNN + Trend allineati")
    if knn_bias == "Ribassista" and structure == "Breakdown":
        return ("Ribassista", "Confermato", "kNN + Breakdown allineati")
    if knn_bias == "Rialzista" and structure == "Breakdown":
        return ("Neutro", "Contro-trend (Breakdown)", "kNN positivo ma rottura tecnica")
    if knn_bias == "Ribassista" and structure == "Rialzista":
        return ("Neutro", "Divergenza (rimbalzo)", "Trend sopra livelli ma kNN debole")
    if knn_bias == "Neutro" and structure == "Breakdown":
        return ("Ribassista", "Debolezza strutturale", "Trend sotto supporto/SMA")
    if knn_bias == "Neutro" and structure == "Rialzista":
        return ("Rialzista", "Supporto tecnico", "Trend impostato al rialzo")
    return (knn_bias, "Parziale / Neutro", "Segnali misti o fascia laterale")


def resolve_bridge_state(bias: str, structure: str, data_ok: bool = True) -> tuple[str, str]:
    """Riconcilia Bias e Struttura tecnica in uno stato esplicito per il dettaglio."""
    if not data_ok:
        return ("Da verificare", "warn")
    if bias == "Ribassista" and structure == "Breakdown":
        return ("Confermato (ribassista)", "aligned_down")
    if bias == "Rialzista" and structure == "Rialzista":
        return ("Confermato (rialzista)", "aligned_up")
    if bias == "Neutro" and structure == "Neutro":
        return ("Neutro", "aligned_flat")
    if structure == "Breakdown":
        return ("Contro-trend (Breakdown)", "div_down")
    if structure == "Rialzista":
        return ("Divergenza (rimbalzo)", "div_up")
    return ("Parziale / Neutro", "div_mixed")


def _level_delta_from_price(price: float, level: float, kind: str) -> tuple[float | None, str]:
    """Calcola la distanza percentuale firmata rispetto al prezzo corrente (< 0 sotto, > 0 sopra)."""
    if not (np.isfinite(price) and np.isfinite(level)) or price <= 0 or level <= 0:
        return None, "N/D"
    delta_pct = ((level - price) / price) * 100.0
    role = "supporto" if kind == "support" else "resistenza"
    if abs(delta_pct) < 0.05:
        return 0.0, f"0.00% (sul {role})"
    pos = "sotto prezzo" if delta_pct < 0 else "sopra prezzo"
    return delta_pct, f"{delta_pct:+.2f}% ({role} {pos})"


def compute_price_structure_signal(
    price_df: pd.DataFrame,
    detail_row: pd.Series | None = None,
    lookback_days: int = 60,
    support_tol_pct: float = 1.5,
    breakout_tol_pct: float = 1.5,
) -> dict:
    """
    Classifica la struttura tecnica recente del titolo in:
    - Breakdown (📉 rottura ribassista sotto il supporto locale / minimo di periodo)
    - Rialzista (📈 struttura sopra trend/supporto e breakout o momentum positivo)
    - Neutro (― consolidamento / fascia laterale o dati insufficienti)
    """
    default_out = {
        "stato": "Neutro",
        "badge": "― Neutro",
        "confidenza": "Bassa",
        "prezzo_rif": np.nan,
        "supporto": np.nan,
        "resistenza": np.nan,
        "sma20": np.nan,
        "sma50": np.nan,
        "dist_supp_pct": np.nan,
        "dist_res_pct": np.nan,
        "motivo": "Storico insufficiente per valutare supporto, resistenza e trend.",
    }
    if price_df is None or price_df.empty or "Close" not in price_df.columns:
        return default_out

    df = price_df.sort_values("Data").drop_duplicates(subset=["Data"]).copy()
    closes = pd.to_numeric(df["Close"], errors="coerce").dropna()
    if len(closes) < 25:
        return default_out

    last_p = float(closes.iloc[-1])
    win = closes.iloc[-min(len(closes), lookback_days) :]
    prev_win = win.iloc[:-1] if len(win) > 1 else win

    support = float(prev_win.min())
    resistance = float(prev_win.max())
    sma20 = float(closes.iloc[-20:].mean())
    sma50 = float(closes.iloc[-50:].mean()) if len(closes) >= 50 else float(closes.mean())

    dist_supp_pct = ((support - last_p) / last_p) * 100.0 if last_p > 0 else np.nan
    dist_res_pct = ((resistance - last_p) / last_p) * 100.0 if last_p > 0 else np.nan

    is_breakdown = (last_p < support * (1.0 - support_tol_pct / 100.0)) or (
        last_p < support and last_p < sma20 and last_p < sma50
    )

    drawdown_60_pct = ((last_p / resistance) - 1.0) * 100.0 if resistance > 0 else 0.0
    is_soft_breakdown = (
        drawdown_60_pct <= -45.0
        and last_p < sma50 * 0.95
        and last_p <= sma20 * 1.03
    )

    is_bullish_breakout = last_p > resistance * (1.0 + breakout_tol_pct / 100.0)
    is_bullish_trend = (last_p > sma20) and (sma20 >= sma50 * 0.995) and (last_p > support * 1.03)

    if is_breakdown or is_soft_breakdown:
        stato = "Breakdown"
        badge = "📉 Breakdown"
        conf = "Alta" if (is_breakdown and last_p < sma20 and last_p < sma50) else "Media"
        motivo = (
            f"Pressione ribassista marcata: {drawdown_60_pct:.1f}% dal max 60gg ({resistance:.2f}), "
            f"sotto SMA50 ({sma50:.2f})."
            if is_soft_breakdown and not is_breakdown
            else f"Prezzo ({last_p:.2f}) sotto il supporto {lookback_days}gg ({support:.2f}, {dist_supp_pct:+.2f}%)."
        )
    elif is_bullish_breakout or is_bullish_trend:
        stato = "Rialzista"
        badge = "📈 Rialzista"
        conf = "Alta" if (is_bullish_breakout or (last_p > sma20 > sma50)) else "Media"
        if is_bullish_breakout:
            motivo = (
                f"Breakout sopra la resistenza {lookback_days}gg ({resistance:.2f}, "
                f"{dist_res_pct:+.2f}%) con struttura impostata al rialzo."
            )
        else:
            motivo = (
                f"Sopra SMA20 ({sma20:.2f}) e SMA50 ({sma50:.2f}) con margine sul supporto "
                f"({support:.2f}, {dist_supp_pct:+.2f}%)."
            )
    else:
        stato = "Neutro"
        badge = "― Neutro"
        conf = "Media" if len(closes) >= 50 else "Bassa"
        motivo = (
            f"Fascia laterale tra supporto {support:.2f} ({dist_supp_pct:+.2f}%) "
            f"e resistenza {resistance:.2f} ({dist_res_pct:+.2f}%)."
        )

    return {
        "stato": stato,
        "badge": badge,
        "confidenza": conf,
        "prezzo_rif": last_p,
        "supporto": support,
        "resistenza": resistance,
        "sma20": sma20,
        "sma50": sma50,
        "dist_supp_pct": dist_supp_pct,
        "dist_res_pct": dist_res_pct,
        "motivo": motivo,
    }


def render_structure_signal_box(
    section_key: str,
    selected_ticker: str,
    price_df: pd.DataFrame,
    detail_row: pd.Series,
):
    """Mostra in Dettaglio Titolo il box Breakdown / Rialzista / Neutro con emoji e grafico livelli."""
    sig = compute_price_structure_signal(price_df, detail_row=detail_row)
    stato = sig["stato"]
    badge_html = (
        f"<span style='color:#ef4444;font-weight:700;'>📉 Breakdown</span>"
        if stato == "Breakdown"
        else (
            f"<span style='color:#22c55e;font-weight:700;'>📈 Rialzista</span>"
            if stato == "Rialzista"
            else "<span style='color:#f1f5f9;font-weight:700;'>― Neutro</span>"
        )
    )
    with st.expander(
        f"Struttura tecnica — {sig['badge']} (confidenza {sig['confidenza']})",
        expanded=True,
    ):
        l1, l2, l3 = st.columns(3)
        l1.markdown(
            f"{'👉 ' if stato == 'Breakdown' else ''}<span style='color:#ef4444;font-weight:700;'>📉 Breakdown</span> (rottura ribassista)",
            unsafe_allow_html=True,
        )
        l2.markdown(
            f"{'👉 ' if stato == 'Rialzista' else ''}<span style='color:#22c55e;font-weight:700;'>📈 Rialzista</span> (trend / breakout)",
            unsafe_allow_html=True,
        )
        l3.markdown(
            f"{'👉 ' if stato == 'Neutro' else ''}<span style='color:#f1f5f9;font-weight:700;'>― Neutro</span> (fascia laterale)",
            unsafe_allow_html=True,
        )

        data_ok = (
            pd.notna(sig["prezzo_rif"])
            and pd.notna(sig["supporto"])
            and pd.notna(sig["resistenza"])
        )
        bias_row = str(detail_row.get("Bias", ""))
        align_row = str(detail_row.get("KNN/Grafico", detail_row.get("Allineamento", "")))
        if not bias_row or not align_row:
            bias_row, align_row, _ = compute_hybrid_bias(detail_row, stato, data_ok=data_ok)

        _, bridge_kind = resolve_bridge_state(bias_row, stato, data_ok=data_ok)
        bridge_color = (
            "#f59e0b"
            if bridge_kind in {"div_down", "div_up", "div_mixed", "warn"}
            else ("#ef4444" if bridge_kind == "aligned_down" else ("#22c55e" if bridge_kind == "aligned_up" else "#cbd5e1"))
        )

        supp_pct, supp_txt = _level_delta_from_price(sig["prezzo_rif"], sig["supporto"], "support")
        res_pct, res_txt = _level_delta_from_price(sig["prezzo_rif"], sig["resistenza"], "resistance")
        supp_val_str = f"{sig['supporto']:.2f}" if pd.notna(sig["supporto"]) else "N/D"
        res_val_str = f"{sig['resistenza']:.2f}" if pd.notna(sig["resistenza"]) else "N/D"
        supp_color = "#f87171" if (supp_pct is not None and supp_pct < 0) else "#cbd5e1"
        res_color = "#4ade80" if (res_pct is not None and res_pct > 0) else "#cbd5e1"

        price_ref = float(sig["prezzo_rif"]) if pd.notna(sig["prezzo_rif"]) else np.nan
        sma20_val = float(sig["sma20"]) if pd.notna(sig["sma20"]) else np.nan
        sma50_val = float(sig["sma50"]) if pd.notna(sig["sma50"]) else np.nan
        sma20_str = f"{sma20_val:.2f}" if np.isfinite(sma20_val) else "N/D"
        sma50_str = f"{sma50_val:.2f}" if np.isfinite(sma50_val) else "N/D"

        def _sma_delta_txt(sma_v: float, label: str) -> tuple[str, str]:
            if not (np.isfinite(price_ref) and np.isfinite(sma_v)) or sma_v <= 0:
                return "N/D", "#94a3b8"
            diff = ((price_ref / sma_v) - 1.0) * 100.0
            if diff >= 0:
                return f"{diff:+.2f}% (sopra {label})", "#4ade80"
            return f"{diff:+.2f}% (sotto {label})", "#f87171"

        sma20_txt, sma20_color = _sma_delta_txt(sma20_val, "SMA 20")
        sma50_txt, sma50_color = _sma_delta_txt(sma50_val, "SMA 50")

        s1, s2, s3, s4, s5 = st.columns(5)
        cards_spec = [
            (
                s1,
                "Stato struttura",
                badge_html,
                bridge_color,
                f"KNN/Grafico: <strong>{html.escape(align_row)}</strong> · Conf. {sig['confidenza']}",
            ),
            (
                s2,
                "Supporto 60gg",
                supp_val_str,
                supp_color,
                html.escape(supp_txt),
            ),
            (
                s3,
                "Resistenza 60gg",
                res_val_str,
                res_color,
                html.escape(res_txt),
            ),
            (
                s4,
                "SMA 20",
                sma20_str,
                sma20_color,
                html.escape(sma20_txt),
            ),
            (
                s5,
                "SMA 50",
                sma50_str,
                sma50_color,
                html.escape(sma50_txt),
            ),
        ]
        for col_box, lbl, val_html, sub_color, sub_html in cards_spec:
            with col_box:
                st.markdown(
                    f"<div class='struct-card'>"
                    f"<div class='struct-card-label'>{lbl}</div>"
                    f"<div class='struct-card-value'>{val_html}</div>"
                    f"<div class='struct-card-sub' style='color:{sub_color};'>{sub_html}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        st.caption(sig["motivo"])

        if price_df is not None and not price_df.empty and len(price_df) >= 20:
            df_full = price_df.sort_values("Data").drop_duplicates(subset=["Data"]).copy()
            df_full["SMA20"] = pd.to_numeric(df_full["Close"], errors="coerce").rolling(20).mean()
            df_full["SMA50"] = pd.to_numeric(df_full["Close"], errors="coerce").rolling(50).mean()
            df_win = df_full.tail(min(len(df_full), 140)).copy()

            base = alt.Chart(df_win).encode(x=alt.X("Data:T", title="Data"))
            l_close = base.mark_line(color="#e2e8f0", strokeWidth=1.8).encode(
                y=alt.Y("Close:Q", title="Prezzo / Livelli", scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip("Data:T", title="Data"),
                    alt.Tooltip("Close:Q", title="Prezzo", format=".2f"),
                ],
            )
            layers = [l_close]
            if pd.notna(sig["supporto"]):
                layers.append(
                    alt.Chart(pd.DataFrame({"y": [float(sig["supporto"])]}))
                    .mark_rule(color="#ef4444", strokeDash=[5, 3], strokeWidth=1.4)
                    .encode(y="y:Q")
                )
            if pd.notna(sig["resistenza"]):
                layers.append(
                    alt.Chart(pd.DataFrame({"y": [float(sig["resistenza"])]}))
                    .mark_rule(color="#22c55e", strokeDash=[5, 3], strokeWidth=1.4)
                    .encode(y="y:Q")
                )
            st.altair_chart(
                alt.layer(*layers).properties(
                    height=210,
                    title=f"{selected_ticker} — Prezzo, Supporto (rosso) e Resistenza (verde)",
                ),
                width="stretch",
            )


SINTESI_BADGE_MAP = {
    "Favorevole": "🟢 Favorevole",
    "Da valutare": "🟡 Da valutare",
    "Cautela": "🔴 Cautela",
}

RISK_BADGE_MAP = {
    "Basso": "🟢 Basso",
    "Medio": "🟡 Medio",
    "Alto": "🔴 Alto",
}

VAL_BADGE_MAP = {
    "Sottovalutata": "🟢 Sottovalutata",
    "In linea": "🟡 In linea",
    "Sopravvalutata": "🔴 Sopravvalutata",
    "N/D": "⚪ N/D",
}

ALERT_BADGE_MAP = {
    "Valuta uscita / Stop": "🔴 Valuta uscita / Stop",
    "Attenzione": "🟡 Attenzione",
    "Mantieni / Monitora": "🟢 Mantieni / Monitora",
}


def render_sell_portfolio_tab():
    """Scheda Sell / Portafoglio: sync cloud via nome/ID e monitoraggio rischio."""
    st.caption(
        "Usa un nome portafoglio per sincronizzare la lista tra PC e telefono (anche per altri utenti, "
        "senza condividere il file Google). Nessun login: non usare per dati sensibili."
    )

    watchlist = get_sell_watchlist()
    current_pid = get_portfolio_id()

    if "sell_pending_pid" in st.session_state:
        st.session_state["sell_id_input"] = st.session_state.pop("sell_pending_pid")
    elif "sell_id_input" not in st.session_state:
        st.session_state["sell_id_input"] = current_pid

    if st.session_state.get("cloud_status_msg"):
        st.success(st.session_state.pop("cloud_status_msg"))
    if st.session_state.get("cloud_error_msg"):
        st.warning(st.session_state.pop("cloud_error_msg"))

    expander_label = (
        f"Nome portafoglio: {current_pid} ({len(watchlist)} posizioni)"
        if current_pid
        else f"Nome portafoglio ({len(watchlist)} posizioni)"
    )

    with st.expander(expander_label, expanded=not bool(current_pid)):
        id_col, load_col, save_col = st.columns([3.7, 1.2, 1.2])
        with id_col:
            st.text_input(
                "Nome portafoglio",
                key="sell_id_input",
                help="Nome univoco salvato nel Foglio tramite Web App. Puoi aprirlo anche con ?id=NOME.",
            )
        with load_col:
            st.write("")
            if st.button(
                "Carica",
                width="stretch",
                disabled=not _sync_url(),
                key="sell_load_cloud_btn",
            ):
                raw_input = st.session_state.get("sell_id_input", "")
                pid_to_load = set_portfolio_id(raw_input, sync_url=True, update_input_key=False)
                if not pid_to_load:
                    st.warning("Inserisci un nome portafoglio valido.")
                else:
                    ok, cloud_tickers, updated_at = load_portfolio_from_cloud(pid_to_load)
                    if ok:
                        st.session_state["sell_pending_pid"] = pid_to_load
                        st.session_state["_cloud_loaded_id"] = pid_to_load
                        st.session_state["_cloud_saved_watchlist"] = list(cloud_tickers)
                        set_sell_watchlist(cloud_tickers, sync_url=True)
                        st.session_state["cloud_status_msg"] = (
                            f"Caricato {pid_to_load} ({len(cloud_tickers)} posizioni"
                            + (f", agg. {updated_at}" if updated_at else "")
                            + ")."
                        )
                        st.rerun()
                    else:
                        st.error(f"Errore caricamento: {updated_at}")
        with save_col:
            st.write("")
            if st.button(
                "Salva",
                type="primary",
                width="stretch",
                disabled=not _sync_url(),
                key="sell_save_cloud_btn",
            ):
                raw_input = st.session_state.get("sell_id_input", "")
                pid_to_save = set_portfolio_id(raw_input, sync_url=True, update_input_key=False)
                if not pid_to_save:
                    st.warning("Inserisci un nome portafoglio valido prima di salvare.")
                else:
                    ok, updated_at = save_portfolio_to_cloud(pid_to_save, watchlist)
                    if ok:
                        st.session_state["sell_pending_pid"] = pid_to_save
                        st.session_state["_cloud_loaded_id"] = pid_to_save
                        st.session_state["_cloud_saved_watchlist"] = list(watchlist)
                        st.session_state["cloud_status_msg"] = (
                            f"Salvato {pid_to_save} ({len(watchlist)} posizioni"
                            + (f", agg. {updated_at}" if updated_at else "")
                            + ")."
                        )
                        st.rerun()
                    else:
                        st.error(f"Errore salvataggio: {updated_at}")

        if not _sync_url():
            st.caption(
                "Sync cloud disattivato: imposta `PORTFOLIO_SYNC_URL` nei Secrets di Streamlit."
            )

        c_paste, c_apply = st.columns([4, 1])
        with c_paste:
            paste_text = st.text_input(
                "Aggiungi ticker (es. UCG.MI, ENI.MI, MC.PA, AAPL)",
                placeholder="Incolla uno o più ticker separati da virgole...",
                key="sell_sync_input",
            )
        with c_apply:
            st.write("")
            if st.button("Aggiungi", width="stretch", key="sell_sync_add_btn"):
                added = parse_tickers(paste_text)
                if added:
                    set_sell_watchlist(watchlist + added, sync_url=True)
                    st.rerun()

        active_pid = get_portfolio_id()
        unsynced = (
            bool(_sync_url())
            and bool(active_pid)
            and st.session_state.get("_cloud_loaded_id") == active_pid
            and st.session_state.get("_cloud_saved_watchlist") != watchlist
        )
        sync_note = " · *Modifiche locali non ancora salvate sul cloud*" if unsynced else ""
        st.caption(f"Posizioni salvate: **{len(watchlist)}**{sync_note}")

        if active_pid or watchlist:
            parts = []
            if active_pid:
                parts.append(f"id={quote(active_pid)}")
            if watchlist:
                parts.append(f"sell={quote(','.join(watchlist))}")
            st.code("?" + "&".join(parts), language="text")

    if not watchlist:
        st.info(
            "Nessun titolo in portafoglio. Vai in una scheda **Buy**, apri **Dettaglio Titolo e Analoghi Storici** "
            "e spunta **Aggiungi in portafoglio**, oppure inserisci un ticker o carica un nome portafoglio."
        )
        return

    with st.expander(f"Gestisci posizioni ({len(watchlist)})", expanded=not bool(current_pid)):
        for ticker in watchlist:
            row_l, row_r = st.columns([5, 1])
            row_l.write(f"**{ticker}**")
            if row_r.button("Elimina", key=f"sell_del_{ticker}", width="stretch"):
                remove_from_sell_watchlist(ticker)
                st.rerun()

        with st.expander("Svuota intero portafoglio"):
            confirm_clear = st.checkbox(
                "Confermo di voler rimuovere tutti i titoli",
                key="sell_clear_confirm",
            )
            if st.button("Svuota tutto", disabled=not confirm_clear, key="sell_clear_btn"):
                clear_all_sell_watchlist()
                st.rerun()

    h_cur = st.session_state.get("sell_horizon", 15)
    t_cur = st.session_state.get("sell_target", 10.0)
    p_cur = st.session_state.get("sell_period", "5y")
    k_cur = st.session_state.get("sell_k", 30)

    with st.expander(
        f"Parametri ({h_cur}gg · soglia +{t_cur:.1f}% · {p_cur} · k={k_cur})",
        expanded=False,
    ):
        p1, p2, p3, p4 = st.columns([1.3, 1.3, 1.1, 1.3])
        with p1:
            horizon_opts_sell = [5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 250]
            horizon_days = st.selectbox(
                "Orizzonte (giorni)",
                options=horizon_opts_sell,
                index=horizon_opts_sell.index(15),
                format_func=lambda x: f"{x} gg",
                key="sell_horizon",
            )
        with p2:
            target_opts_sell = [1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0]
            target_ret_pct = st.selectbox(
                "Soglia riferimento (+%)",
                options=target_opts_sell,
                index=target_opts_sell.index(10.0),
                format_func=lambda x: f"+{x:.0f}%" if float(x).is_integer() else f"+{x:.1f}%",
                key="sell_target",
            )
        with p3:
            period = st.selectbox("Storico", ["1y", "2y", "3y", "5y", "10y"], index=3, key="sell_period")
        with p4:
            k_opts_sell = [10, 15, 20, 25, 30, 40, 50, 60]
            k_neighbors = st.selectbox(
                "Analoghi (k)",
                options=k_opts_sell,
                index=k_opts_sell.index(30),
                key="sell_k",
            )

        default_sell_sp500 = bool(
            st.session_state.get("azioni_scan_state", {}).get("sp500_bench", False)
        )
        if "sell_sp500_bench" not in st.session_state:
            st.session_state["sell_sp500_bench"] = default_sell_sp500
        include_sp500_sell = st.checkbox(
            "Benchmark Fair Value su intero S&P 500 (500 titoli, cache 3h)",
            key="sell_sp500_bench",
            help="FTSE MIB, CAC 40 e S&P 500 usano l'intero indice. Allineato di default con la scheda Azioni.",
        )

    raw_results = run_full_scan(
        tuple(watchlist),
        period=period,
        k=k_neighbors,
        horizon_days=horizon_days,
        target_ret_pct=target_ret_pct,
        default_category="Portafoglio",
    )

    if not raw_results:
        st.warning("Impossibile calcolare le metriche per i ticker in portafoglio.")
        return

    df_sell = ensure_result_schema(pd.DataFrame(raw_results))
    sp500_sell_active = bool(st.session_state.get("sell_sp500_bench", False))
    df_sell = enrich_with_fair_value(
        df_sell,
        include_sp500_benchmark=sp500_sell_active,
    )

    med_col = f"Rend. Mediano {horizon_days}gg"
    p10_col = f"Rischio P10 {horizon_days}gg"
    df_sell[med_col] = df_sell.get("Rend. Mediano", 0.0)
    df_sell[p10_col] = df_sell.get("Rischio P10", 0.0)

    def _exit_label(row) -> str:
        p10 = float(row.get("Rischio P10", 0.0))
        med = float(row.get("Rend. Mediano", 0.0))
        if p10 < -18.0 or med < -3.0:
            return "Valuta uscita / Stop"
        if p10 < -10.0 or med < 0.0:
            return "Attenzione"
        return "Mantieni / Monitora"

    alert_badge_map = ALERT_BADGE_MAP
    sintesi_badge_map = SINTESI_BADGE_MAP
    val_badge_map = VAL_BADGE_MAP
    alert_order = {
        "Valuta uscita / Stop": 0,
        "Attenzione": 1,
        "Mantieni / Monitora": 2,
    }

    raw_alerts = [_exit_label(r) for _, r in df_sell.iterrows()]
    df_sell["_alert_rank"] = pd.Series(raw_alerts, index=df_sell.index).map(alert_order).fillna(9)
    df_sell["Alert Uscita"] = [alert_badge_map.get(a, a) for a in raw_alerts]
    df_sell["Sintesi"] = [sintesi_badge_map.get(str(s), str(s)) for s in df_sell["Sintesi"]]
    df_sell["Valutazione"] = [val_badge_map.get(str(v), str(v)) for v in df_sell["Valutazione"]]

    hybrid_bias_vals = []
    align_vals = []
    for _, r in df_sell.iterrows():
        t_sym = str(r["Ticker"])
        p_df = fetch_price_history(t_sym, "6mo")
        sig_r = compute_price_structure_signal(p_df, detail_row=r)
        data_ok_r = (
            pd.notna(sig_r["prezzo_rif"])
            and pd.notna(sig_r["supporto"])
            and pd.notna(sig_r["resistenza"])
        )
        b_h, a_h, _ = compute_hybrid_bias(r, sig_r["stato"], data_ok=data_ok_r)
        hybrid_bias_vals.append(b_h)
        align_vals.append(a_h)

    df_sell["Bias"] = hybrid_bias_vals
    df_sell["KNN/Grafico"] = align_vals

    df_sell = (
        df_sell.sort_values(
            by=["_alert_rank", p10_col, med_col],
            ascending=[True, True, True],
        )
        .drop(columns=["_alert_rank"])
        .reset_index(drop=True)
    )

    with st.expander("Legenda", expanded=False):
        st.markdown(
            "- **Alert Uscita**: *Valuta uscita / Stop* (P10 < -18% o Mediano < -3%) · "
            "*Attenzione* (P10 < -10% o Mediano < 0%) · *Mantieni / Monitora* (resto)\n"
            "- **Valutazione FV**: *Sottovalutata* (≤ -15% vs Fair Value) · *In linea* (-15%..+15%) · "
            "*Sopravvalutata* (≥ +15%)\n"
            "- **Bias (ibrido)**: combina *kNN* (Mediano/P10) con la *Struttura tecnica* 60gg; "
            "i contrasti netti vengono declassati a *Neutro*\n"
            "- **KNN/Grafico**: *Confermato* (kNN e struttura concordi), *Contro-trend (Breakdown)*, "
            "*Divergenza (rimbalzo)*, *Debolezza strutturale*, *Supporto tecnico* o *Parziale / Neutro*\n"
            "- **Sintesi**: *Favorevole* (Match Alta + Prob. Target ≥ 30% + P10 ≥ -15%) · "
            "*Cautela* (Match Bassa, Prob. Target < 15% o P10 < -20%) · *Da valutare* (intermedio)"
        )

    cols_sell = [
        "Ticker",
        "Azienda",
        "Alert Uscita",
        "Bias",
        "KNN/Grafico",
        "Prezzo",
        med_col,
        p10_col,
        "Dist. Media",
        "Sintesi",
    ]

    def _color_signed_sell(val):
        try:
            v = float(val)
            if v > 0:
                return "color: #4ade80;"
            if v < 0:
                return "color: #f87171;"
        except Exception:
            pass
        return ""

    def _color_bias_align(val):
        s = str(val or "")
        if "Contro-trend" in s or "Divergenza" in s or "Debolezza" in s or "Da verificare" in s:
            return "color: #f59e0b; font-weight: 600;"
        if "Confermato" in s or "Rialzista" in s or "Supporto tecnico" in s:
            return "color: #4ade80; font-weight: 600;"
        if "Ribassista" in s:
            return "color: #f87171; font-weight: 600;"
        if "Neutro" in s or "Parziale" in s:
            return "color: #cbd5e1;"
        return ""

    styled_sell = (
        df_sell[cols_sell]
        .style.map(_color_signed_sell, subset=[med_col, p10_col])
        .map(_color_bias_align, subset=["Bias", "KNN/Grafico"])
    )

    sell_event = st.dataframe(
        styled_sell,
        column_config={
            "Alert Uscita": st.column_config.TextColumn("Alert Uscita"),
            "Bias": st.column_config.TextColumn("Bias"),
            "KNN/Grafico": st.column_config.TextColumn("KNN/Grafico"),
            "Prezzo": st.column_config.NumberColumn("Prezzo", format="%.2f"),
            med_col: st.column_config.NumberColumn(med_col, format="%+.2f%%"),
            p10_col: st.column_config.NumberColumn(p10_col, format="%+.2f%%"),
            "Dist. Media": st.column_config.NumberColumn("Dist. Media", format="%.2f"),
            "Sintesi": st.column_config.TextColumn("Sintesi"),
        },
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="sell_table_sel",
    )

    st.markdown("### Dettaglio Posizione in Portafoglio")
    sel_sell_rows = sell_event.selection.rows if sell_event and sell_event.selection else []
    selected_sell_idx = sel_sell_rows[0] if sel_sell_rows and sel_sell_rows[0] < len(df_sell) else 0
    row_sel = df_sell.iloc[selected_sell_idx]
    selected_sell_ticker = str(row_sel["Ticker"])
    st.caption(
        f"Posizione selezionata: **{selected_sell_ticker}** — {row_sel.get('Azienda', '')} "
        "(clicca una riga nella tabella sopra per cambiare)"
    )

    render_price_and_analogs_detail(
        section_key="sell_detail",
        selected_ticker=selected_sell_ticker,
        detail_row=row_sel,
        horizon_days=horizon_days,
        target_ret_pct=target_ret_pct,
        show_portfolio_checkbox=False,
        context_df=df_sell,
        include_sp500_benchmark=sp500_sell_active,
    )


# --- SIDEBAR & HEADER ---
with st.sidebar:
    st.markdown("### Gestione dati")
    st.caption("Valutazioni in cache 3h, prezzi e analoghi 1h, eventi 12h.")
    if st.button("Svuota cache dati", width="stretch", key="sidebar_clear_cache"):
        st.cache_data.clear()
        st.session_state.pop("_fv_failed_cache", None)
        st.success("Cache svuotata. Riesegui l'analisi per aggiornare i dati.")
        st.rerun()

st.title("Scanner Mercati")

tab_azioni, tab_etf, tab_sell = st.tabs([
    "Azioni",
    "ETF",
    "Sell / Portafoglio",
])

with tab_azioni:
    render_asset_tab(
        section_key="azioni",
        subtitle="Analisi kNN su azioni (FTSE MIB, CAC 40, S&P 500 o liste personalizzate).",
        default_tickers=FTSE_MIB_TICKERS,
        default_horizon=15,
        default_target_ret=10.0,
        default_period="5y",
        default_category="Azioni",
        allow_market_baskets=True,
    )

with tab_etf:
    render_asset_tab(
        section_key="etf",
        subtitle="Analisi kNN su ETF principali.",
        default_tickers=sorted(list(ETF_PRINCIPALI)),
        default_horizon=20,
        default_target_ret=5.0,
        default_period="5y",
        default_category="ETF",
        allow_market_baskets=False,
    )

with tab_sell:
    render_sell_portfolio_tab()