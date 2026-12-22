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
    """Recupera settore, multipli (P/E, P/B) e target consenso da yfinance con cache 3h."""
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
    include_sp500_benchmark: bool = True,
) -> pd.DataFrame:
    """
    Calcola Fair Value stimato confrontando multipli (P/E, P/B) con le mediane di settore.
    - FTSE MIB, CAC 40 e (di default) S&P 500: su indice completo (cache 3h).
    - ETF: esclusi dal confronto settoriale (Fair Value / Scost. FV -> N/D).
    """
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


def compute_freefall_metrics_from_df(price_df: pd.DataFrame | None) -> dict:
    """Calcola Indice Caduta (0-100), flag Caduta libera e striscia recente di cali <= -4%."""
    empty = {"Indice Caduta": 0.0, "Caduta libera": False, "Streak -4%": 0}
    if price_df is None or price_df.empty or "Close" not in price_df.columns:
        return empty

    s = pd.to_numeric(price_df["Close"], errors="coerce").dropna()
    if len(s) < 10:
        return empty

    ret_1d = s.pct_change().dropna() * 100.0
    if ret_1d.empty:
        return empty

    severe = (ret_1d <= -4.0).to_numpy(dtype=bool)
    streak = 0
    for flag in reversed(severe[-10:]):
        if flag:
            streak += 1
        else:
            break

    win = s.iloc[-20:] if len(s) >= 20 else s
    win_max = float(win.max())
    dd_20 = ((float(s.iloc[-1]) / win_max) - 1.0) * 100.0 if win_max > 0 else 0.0
    score = float(np.clip(streak * 22.0 + max(0.0, -dd_20) * 1.5, 0.0, 100.0))
    is_ff = bool(streak >= 4 or score >= 75.0)
    return {
        "Indice Caduta": round(score, 1),
        "Caduta libera": is_ff,
        "Streak -4%": int(streak),
    }


def apply_freefall_regime(
    df: pd.DataFrame,
    period: str = "1y",
    downgrade_sell: bool = False,
) -> pd.DataFrame:
    """Aggiunge le metriche di caduta libera riutilizzando la cache prezzi e declassa Sintesi se attiva."""
    out = df.copy()
    if out.empty or "Ticker" not in out.columns:
        return out

    metrics = []
    for t in out["Ticker"].astype(str):
        hist = fetch_price_history(t, period)
        metrics.append(compute_freefall_metrics_from_df(hist))

    m_df = pd.DataFrame(metrics, index=out.index)
    out["Indice Caduta"] = m_df["Indice Caduta"]
    out["Caduta libera"] = m_df["Caduta libera"]
    out["Streak -4%"] = m_df["Streak -4%"]

    if "Sintesi" in out.columns:
        ff_mask = out["Caduta libera"] == True
        out.loc[ff_mask & (out["Sintesi"] == "Favorevole"), "Sintesi"] = "Da valutare"
        if downgrade_sell:
            out.loc[ff_mask & (out["Indice Caduta"] >= 85.0), "Sintesi"] = "Cautela"

    return out
