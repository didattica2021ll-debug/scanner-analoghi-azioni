import io
import re

import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from scanner import (
    NOMI_FTSE_MIB,
    analyze_single_df,
    classify_match_quality,
    classify_risk_profile,
    detect_market,
    download_batch,
)

st.set_page_config(
    page_title="Scanner Azioni — Analoghi Storici",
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
    st.sidebar.warning("S&P 500 da Wikipedia non disponibile; uso lista USA base.")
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
    st.sidebar.warning("NASDAQ 100 da Wikipedia non disponibile; uso lista USA base.")
    return WATCHLIST_USA_BASE


@st.cache_data(ttl=86400, show_spinner=False)
def resolve_company_names(tickers_tuple: tuple[str, ...]) -> dict[str, str]:
    """Restituisce il nome esteso per ciascun ticker usando dizionari noti e fallback yfinance."""
    known_names: dict[str, str] = {}
    known_names.update(NOMI_FTSE_MIB)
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
def resolve_markets(tickers_tuple: tuple[str, ...]) -> dict[str, str]:
    """Associa a ciascun ticker il mercato/paniere di riferimento in modo discreto."""
    sp500 = set(get_sp500_names_and_tickers().keys())
    nasdaq100 = set(get_nasdaq100_names_and_tickers().keys())

    market_map: dict[str, str] = {}
    for t in tickers_tuple:
        tu = t.upper().strip()
        if tu.endswith(".MI") or tu in NOMI_FTSE_MIB:
            market_map[t] = "FTSE MIB"
        elif tu in nasdaq100:
            market_map[t] = "NASDAQ 100"
        elif tu in sp500:
            market_map[t] = "S&P 500"
        elif "." not in tu:
            market_map[t] = "USA"
        else:
            market_map[t] = detect_market(tu)
    return market_map


@st.cache_data(ttl=3600, show_spinner=False)
def run_full_scan(tickers_tuple: tuple[str, ...], period: str, k: int) -> list[dict]:
    """Esegue la scansione a blocchi di 50 titoli con cache di 1 ora."""
    tickers = list(tickers_tuple)
    names_map = resolve_company_names(tickers_tuple)
    markets_map = resolve_markets(tickers_tuple)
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
                    company_name=names_map.get(t, t),
                    market_label=markets_map.get(t, detect_market(t)),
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
        out["Mercato"] = out["Ticker"].apply(detect_market) if "Ticker" in out.columns else "Altro / Estero"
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

    return out


# --- SIDEBAR ---
st.sidebar.header("Parametri")

OPZIONI_MERCATI = [
    "FTSE MIB Completo (40 titoli .MI)",
    "NASDAQ 100 (USA)",
    "S&P 500 Completo (500 titoli USA)",
    "Watchlist USA Rapida",
    "Personalizzata / Carica File",
]

mercati_selezionati = st.sidebar.multiselect(
    "Seleziona uno o più panieri / mercati",
    options=OPZIONI_MERCATI,
    default=["FTSE MIB Completo (40 titoli .MI)"],
)

uploaded_tickers = []
if "Personalizzata / Carica File" in mercati_selezionati:
    uploaded_file = st.sidebar.file_uploader(
        "Carica file .txt o .csv con i ticker",
        type=["txt", "csv"],
    )
    if uploaded_file is not None:
        content = uploaded_file.read().decode("utf-8", errors="ignore")
        uploaded_tickers = parse_tickers(content)
        st.sidebar.success(f"Caricati {len(uploaded_tickers)} ticker dal file.")

combined_tickers: list[str] = []
seen_tickers: set[str] = set()

for m in mercati_selezionati:
    if m == "FTSE MIB Completo (40 titoli .MI)":
        lista = FTSE_MIB_TICKERS
    elif m == "NASDAQ 100 (USA)":
        lista = get_nasdaq100_tickers()
    elif m == "S&P 500 Completo (500 titoli USA)":
        lista = get_sp500_tickers()
    elif m == "Watchlist USA Rapida":
        lista = WATCHLIST_USA_BASE
    else:
        lista = uploaded_tickers

    for t in lista:
        if t not in seen_tickers:
            seen_tickers.add(t)
            combined_tickers.append(t)

default_list = combined_tickers if combined_tickers else ["ENI.MI", "UCG.MI", "AAPL", "NVDA"]

tickers_text = st.sidebar.text_area(
    f"Ticker da analizzare ({len(default_list)} selezionati)",
    value=", ".join(default_list),
    height=130,
)

period = st.sidebar.selectbox(
    "Storico da analizzare",
    options=["3y", "5y", "10y"],
    index=1,
)

k_neighbors = st.sidebar.slider(
    "Numero di analoghi storici (k)",
    min_value=10,
    max_value=60,
    value=30,
    step=5,
)

st.sidebar.markdown("---")
st.sidebar.subheader("Filtri Risultati")
min_prob = st.sidebar.slider("Prob. minima >= +10% (%)", 0, 80, 0, step=5)
max_dist = st.sidebar.slider("Dist. Media massima (qualità match)", 0.5, 5.0, 3.0, step=0.1)
min_p10 = st.sidebar.slider("Rischio P10 minimo (%)", -40, 0, -40, step=2)

run_btn = st.sidebar.button("Avvia analisi", type="primary", use_container_width=True)

# --- MAIN AREA ---
st.title("Scanner Azioni — Analoghi Storici a 15 Sedute")
st.caption(
    "Confronta la configurazione tecnica attuale di ciascun titolo con i casi storici più simili "
    "e misura la frequenza di rendimenti >= +10% dopo 15 giorni di borsa."
)

if run_btn:
    st.session_state["active_tickers"] = tuple(parse_tickers(tickers_text))
    st.session_state["active_period"] = period
    st.session_state["active_k"] = k_neighbors

if "active_tickers" in st.session_state and st.session_state["active_tickers"]:
    tickers_to_run = st.session_state["active_tickers"]
    p_run = st.session_state["active_period"]
    k_run = st.session_state["active_k"]

    raw_results = run_full_scan(tickers_to_run, p_run, k_run)

    if not raw_results:
        st.warning("Nessun risultato valido trovato per i ticker selezionati.")
    else:
        df_res = ensure_result_schema(pd.DataFrame(raw_results))

        f_col1, f_col2, f_col3 = st.columns([1, 1, 1])
        mercati_disponibili = sorted(df_res["Mercato"].unique().tolist())
        qualita_disponibili = ["Alta", "Media", "Bassa"]
        rischio_disponibili = ["Basso", "Medio", "Alto"]

        with f_col1:
            filtro_mercati = st.multiselect(
                "Filtra per Mercato",
                options=mercati_disponibili,
                default=mercati_disponibili,
            )
        with f_col2:
            filtro_qualita = st.multiselect(
                "Filtra per Qualità Match",
                options=qualita_disponibili,
                default=qualita_disponibili,
            )
        with f_col3:
            filtro_rischio = st.multiselect(
                "Filtra per Profilo Rischio",
                options=rischio_disponibili,
                default=rischio_disponibili,
            )

        df_filtered = df_res[
            (df_res["Mercato"].isin(filtro_mercati))
            & (df_res["Qualità Match"].isin(filtro_qualita))
            & (df_res["Profilo Rischio"].isin(filtro_rischio))
            & (df_res["Prob. >= +10%"] >= min_prob)
            & (df_res["Dist. Media"] <= max_dist)
            & (df_res["Rischio P10"] >= min_p10)
        ].sort_values(
            by=["Prob. >= +10%", "Rend. Mediano 15gg"],
            ascending=[False, False],
        )

        col1, col2, col3 = st.columns(3)
        col1.metric("Titoli analizzati", len(df_res))
        col2.metric("Titoli dopo i filtri", len(df_filtered))
        top_ticker = df_filtered.iloc[0]["Ticker"] if not df_filtered.empty else "—"
        top_prob = f"{df_filtered.iloc[0]['Prob. >= +10%']}%" if not df_filtered.empty else "—"
        col3.metric("Miglior opportunità", top_ticker, top_prob)

        cols_display = [
            "Ticker",
            "Azienda",
            "Mercato",
            "Profilo Rischio",
            "Qualità Match",
            "Prezzo",
            "Prob. >= +10%",
            "Rend. Medio 15gg",
            "Rend. Mediano 15gg",
            "Rischio P10",
            "Dist. Media",
        ]
        existing_cols_display = [c for c in cols_display if c in df_filtered.columns]

        st.dataframe(
            df_filtered[existing_cols_display],
            use_container_width=True,
            hide_index=True,
        )

        if not df_filtered.empty:
            st.markdown("### Dettaglio Analoghi Storici per Titolo")
            selected_ticker = st.selectbox(
                "Scegli un titolo dalla classifica per ispezionare i singoli episodi storici:",
                options=df_filtered["Ticker"].tolist(),
            )
            detail_row = df_filtered[df_filtered["Ticker"] == selected_ticker].iloc[0]
            analog_df = detail_row["Analoghi"]

            c1, c2 = st.columns([2, 1])
            with c1:
                st.bar_chart(
                    analog_df.set_index("Data")["Rend. 15gg (%)"],
                    use_container_width=True,
                )
            with c2:
                st.dataframe(analog_df, use_container_width=True, hide_index=True)
else:
    st.info("Seleziona uno o più mercati nella barra a sinistra e clicca su **Avvia analisi**.")