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

PRICE_RANGE_MAP = {
    "6 mesi": "6mo",
    "1 anno": "1y",
    "2 anni": "2y",
}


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
                min_value=0.5,
                max_value=50.0,
                value=float(default_target_ret),
                step=0.5,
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
            k_neighbors = st.slider(
                "Analoghi (k)",
                min_value=10,
                max_value=60,
                value=30,
                step=5,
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
            base_list = combined_tickers if combined_tickers else ["ENI.MI", "UCG.MI", "AAPL", "NVDA"]
        else:
            base_list = list(default_tickers)

        tickers_key = f"{section_key}_tickers_text"
        sig_key = f"{section_key}_base_sig"
        base_sig = tuple(base_list)

        if st.session_state.get(sig_key) != base_sig:
            st.session_state[sig_key] = base_sig
            st.session_state[tickers_key] = ", ".join(base_list)

        tickers_text = st.text_area(
            f"Ticker ({len(base_list)} disponibili)",
            height=72,
            key=tickers_key,
            help="Si aggiorna automaticamente al cambio paniere; puoi anche modificarlo o ridurlo a mano prima di avviare l'analisi.",
        )

        run_btn = st.button(
            "Avvia analisi",
            type="primary",
            use_container_width=True,
            key=f"{section_key}_run_btn",
        )

    state_key = f"{section_key}_scan_state"
    if run_btn:
        parsed = tuple(parse_tickers(tickers_text))
        st.session_state[state_key] = {
            "tickers": parsed,
            "period": period,
            "k": k_neighbors,
            "horizon": horizon_days,
            "target_ret": target_ret_pct,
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

        with st.expander("Filtri risultati", expanded=True):
            st.caption(
                "Spostare a destra **Prob. minima** o a sinistra **Dist. Media** stringe la selezione; "
                "spostare a destra **Rischio P10 minimo** esclude i ribassi storici più pesanti."
            )

            f_top1, f_top2, f_top3, f_top4 = st.columns([1, 1, 1, 1])
            qualita_disponibili = ["Alta", "Media", "Bassa"]
            rischio_disponibili = ["Basso", "Medio", "Alto"]
            sintesi_disponibili = ["Favorevole", "Da valutare", "Cautela"]

            with f_top1:
                filtro_mercati = st.multiselect(
                    "Mercato",
                    options=mercati_disponibili,
                    key=merc_flt_key,
                    help="Filtra per paniere o listino di provenienza (es. FTSE MIB, S&P 500).",
                )
            with f_top2:
                filtro_sintesi = st.multiselect(
                    "Sintesi",
                    options=sintesi_disponibili,
                    default=sintesi_disponibili,
                    key=f"{section_key}_flt_sintesi",
                    help=(
                        "Favorevole: Match Alta + Prob. >= 30% + P10 >= -15%; "
                        "Cautela: Match Bassa o Prob. < 15% o P10 < -20%; Da valutare: casi intermedi."
                    ),
                )
            with f_top3:
                filtro_qualita = st.multiselect(
                    "Qualità Match",
                    options=qualita_disponibili,
                    default=qualita_disponibili,
                    key=f"{section_key}_flt_qual",
                    help="Alta: dist. <= 1.8, Media: <= 2.8, Bassa: > 2.8.",
                )
            with f_top4:
                filtro_rischio = st.multiselect(
                    "Profilo Rischio",
                    options=rischio_disponibili,
                    default=rischio_disponibili,
                    key=f"{section_key}_flt_risk",
                    help="Basso: P10 >= -8%, Medio: >= -18%, Alto: < -18%.",
                )

            f_bot1, f_bot2, f_bot3 = st.columns([1, 1, 1])
            with f_bot1:
                min_prob = st.slider(
                    f"Prob. minima >= +{t_active:.1f}% (%)",
                    0, 90, 0, step=5,
                    key=f"{section_key}_min_prob",
                    help="Più è alto, meno titoli passano.",
                )
            with f_bot2:
                max_dist = st.slider(
                    "Dist. Media massima",
                    0.5, 5.0, 3.0, step=0.1,
                    key=f"{section_key}_max_dist",
                    help="Più è basso, più il match richiesto è fedele.",
                )
            with f_bot3:
                min_p10 = st.slider(
                    "Rischio P10 minimo (%)",
                    -50, 0, -40, step=2,
                    key=f"{section_key}_min_p10",
                    help="Verso 0% esclude i ribassi storici più severi.",
                )

        mask = (
            df_res["Mercato"].isin(filtro_mercati)
            & df_res["Sintesi"].isin(filtro_sintesi)
            & df_res["Qualità Match"].isin(filtro_qualita)
            & df_res["Profilo Rischio"].isin(filtro_rischio)
            & (df_res[prob_col] >= min_prob)
            & (df_res["Dist. Media"] <= max_dist)
            & (df_res["Rischio P10"] >= min_p10)
        )

        df_filtered = df_res[mask].sort_values(
            by=[prob_col, med_col],
            ascending=[False, False],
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

        st.dataframe(
            df_filtered[cols_display],
            column_config=column_config,
            use_container_width=True,
            hide_index=True,
        )

        if not df_filtered.empty:
            st.markdown("### Dettaglio Titolo e Analoghi Storici")
            sel_col, range_col = st.columns([2, 1.2])
            with sel_col:
                selected_ticker = st.selectbox(
                    "Scegli uno strumento per ispezionare prezzo e episodi storici:",
                    options=df_filtered["Ticker"].tolist(),
                    key=f"{section_key}_detail_sel",
                )
            with range_col:
                selected_range = st.radio(
                    "Orizzonte grafico prezzo",
                    options=["6 mesi", "1 anno", "2 anni"],
                    horizontal=True,
                    key=f"{section_key}_price_range",
                )

            detail_row = df_filtered[df_filtered["Ticker"] == selected_ticker].iloc[0]
            analog_df = detail_row["Analoghi"] if "Analoghi" in detail_row else None
            ret_col = detail_row.get("ret_col_label", f"Rend. {h_active}gg (%)")

            # --- GRAFICO PREZZO 6M / 1A / 2A (SOLO LINEA + FASCIA BOLLINGER + SMA 20 TRATTEGGIATA) ---
            show_boll = st.checkbox(
                "Mostra Bande di Bollinger (SMA 20, ±2σ)",
                value=False,
                key=f"{section_key}_show_boll",
            )

            price_df = fetch_price_history(selected_ticker, PRICE_RANGE_MAP[selected_range])
            if not price_df.empty:
                price_df = price_df.sort_values("Data").drop_duplicates(subset=["Data"]).copy()
                price_df["Data_str"] = price_df["Data"].dt.strftime("%Y-%m-%d")

                start_p = float(price_df["Close"].iloc[0])
                end_p = float(price_df["Close"].iloc[-1])
                min_p = float(price_df["Close"].min())
                max_p = float(price_df["Close"].max())
                var_pct = ((end_p / start_p) - 1.0) * 100.0 if start_p else 0.0

                pm1, pm2, pm3, pm4 = st.columns(4)
                pm1.metric(f"Variazione ({selected_range})", f"{var_pct:+.2f}%")
                pm2.metric("Ultimo prezzo", f"{end_p:.2f}")
                pm3.metric(f"Minimo {selected_range}", f"{min_p:.2f}")
                pm4.metric(f"Massimo {selected_range}", f"{max_p:.2f}")

                line_color = "#16a34a" if var_pct >= 0 else "#dc2626"

                y_domain_min = min_p
                y_domain_max = max_p
                layers = []

                if show_boll:
                    mid = price_df["Close"].rolling(20).mean()
                    std = price_df["Close"].rolling(20).std()
                    price_df["BB_mid"] = mid
                    price_df["BB_upper"] = mid + 2.0 * std
                    price_df["BB_lower"] = mid - 2.0 * std

                    boll_df = price_df.dropna(subset=["BB_mid", "BB_upper", "BB_lower"]).copy()
                    if not boll_df.empty:
                        y_domain_min = min(y_domain_min, float(boll_df["BB_lower"].min()))
                        y_domain_max = max(y_domain_max, float(boll_df["BB_upper"].max()))

                        band_ribbon = (
                            alt.Chart(boll_df)
                            .mark_area(
                                color="#38bdf8",
                                opacity=0.22,
                                interpolate="linear",
                            )
                            .encode(
                                x=alt.X("Data:T", title="Data", axis=alt.Axis(format="%d %b %y")),
                                y=alt.Y(
                                    "BB_lower:Q",
                                    title="Prezzo di chiusura (rettificato)",
                                    scale=alt.Scale(domain=[y_domain_min, y_domain_max], nice=True),
                                ),
                                y2="BB_upper:Q",
                                tooltip=[
                                    alt.Tooltip("Data_str:N", title="Data"),
                                    alt.Tooltip("BB_upper:Q", title="Banda sup. (+2σ)", format="%.2f"),
                                    alt.Tooltip("BB_lower:Q", title="Banda inf. (-2σ)", format="%.2f"),
                                ],
                            )
                        )

                        sma_dashed = (
                            alt.Chart(boll_df)
                            .mark_line(
                                color="#f8fafc",
                                strokeWidth=2.0,
                                strokeDash=[6, 4],
                                opacity=0.95,
                            )
                            .encode(
                                x=alt.X("Data:T"),
                                y=alt.Y(
                                    "BB_mid:Q",
                                    scale=alt.Scale(domain=[y_domain_min, y_domain_max], nice=True),
                                ),
                                tooltip=[
                                    alt.Tooltip("Data_str:N", title="Data"),
                                    alt.Tooltip("BB_mid:Q", title="SMA 20", format="%.2f"),
                                ],
                            )
                        )
                        layers.extend([band_ribbon, sma_dashed])

                price_line = (
                    alt.Chart(price_df)
                    .mark_line(color=line_color, strokeWidth=2.5)
                    .encode(
                        x=alt.X("Data:T", title="Data", axis=alt.Axis(format="%d %b %y")),
                        y=alt.Y(
                            "Close:Q",
                            title="Prezzo di chiusura (rettificato)",
                            scale=alt.Scale(domain=[y_domain_min, y_domain_max], nice=True),
                        ),
                        tooltip=[
                            alt.Tooltip("Data_str:N", title="Data"),
                            alt.Tooltip("Close:Q", title="Prezzo", format="%.2f"),
                        ],
                    )
                )
                layers.append(price_line)

                price_chart = (
                    alt.layer(*layers)
                    .resolve_scale(y="shared")
                    .properties(
                        height=280,
                        title=f"{selected_ticker} — Andamento prezzo ({selected_range})",
                    )
                )
                st.altair_chart(price_chart, use_container_width=True)
            else:
                st.info("Serie storica del prezzo non disponibile per l'intervallo selezionato.")

            # --- ANALOGHI STORICI ---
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
                        lambda x: f"Target (>= +{t_active:.1f}%)"
                        if x >= t_active
                        else ("Positivo (0%..target)" if x >= 0 else "Negativo (< 0%)")
                    )

                    y_min = min(-5.0, float(plot_df["Rend_num"].min()) * 1.1)
                    y_max = max(t_active + 2.0, float(plot_df["Rend_num"].max()) * 1.1)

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
                                title=f"Rendimento a {h_active} sedute (%)",
                                scale=alt.Scale(domain=[y_min, y_max]),
                            ),
                            color=alt.Color(
                                "Esito:N",
                                title="Fascia rendimento",
                                scale=alt.Scale(
                                    domain=[
                                        f"Target (>= +{t_active:.1f}%)",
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
                        alt.Chart(pd.DataFrame({"y": [t_active]}))
                        .mark_rule(strokeDash=[2, 2], color="#22c55e")
                        .encode(y="y:Q")
                    )

                    chart = (bars + zero_line + target_line).properties(
                        height=340,
                        title=f"{selected_ticker} — Rendimenti a {h_active} sedute nei {len(plot_df)} analoghi",
                    )
                    st.altair_chart(chart, use_container_width=True)
                else:
                    st.info("Nessun dettaglio analoghi disponibile per questo strumento.")

            with c2:
                if isinstance(analog_df, pd.DataFrame) and not analog_df.empty:
                    table_analog = (
                        analog_df.sort_values(ret_col, ascending=False)
                        if ret_col in analog_df.columns
                        else analog_df
                    )
                    analog_col_cfg = {}
                    if ret_col in table_analog.columns:
                        analog_col_cfg[ret_col] = st.column_config.NumberColumn(
                            ret_col, format="%+.2f%%"
                        )
                    st.dataframe(
                        table_analog,
                        column_config=analog_col_cfg,
                        use_container_width=True,
                        hide_index=True,
                        height=340,
                    )
        else:
            st.info("Nessun risultato soddisfa i filtri attivi.")
    else:
        st.info("Imposta i parametri qui sopra e clicca su **Avvia analisi**.")


# --- HEADER & SEZIONI ---
st.title("Scanner Mercati — Analoghi Storici")

tab_azioni, tab_etf, tab_fondi, tab_bond = st.tabs([
    "Azioni",
    "ETF",
    "Fondi",
    "Titoli di Stato",
])

with tab_azioni:
    render_asset_tab(
        section_key="azioni",
        subtitle="Confronta la configurazione tecnica attuale delle azioni con i casi storici più simili.",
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
        subtitle="Analisi storica su ETF quotati con periodo (5–252 giorni) e soglia di rendimento regolabili.",
        default_tickers=sorted(list(ETF_PRINCIPALI.keys())),
        default_horizon=20,
        default_target_ret=4.0,
        default_period="5y",
        default_category="ETF",
        allow_market_baskets=False,
    )

with tab_fondi:
    render_asset_tab(
        section_key="fondi",
        subtitle="Analisi storica su fondi disponibili su Yahoo Finance con periodo e rendimento regolabili.",
        default_tickers=sorted(list(FONDI_PREDEFINITI.keys())),
        default_horizon=30,
        default_target_ret=3.0,
        default_period="5y",
        default_category="Fondi",
        allow_market_baskets=False,
    )

with tab_bond:
    render_asset_tab(
        section_key="bond",
        subtitle="Analisi storica su ETF obbligazionari governativi / monetari con periodo e rendimento regolabili.",
        default_tickers=sorted(list(TITOLI_STATO_ETF.keys())),
        default_horizon=20,
        default_target_ret=1.5,
        default_period="5y",
        default_category="Titoli di Stato",
        allow_market_baskets=False,
    )