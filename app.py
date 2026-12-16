import io
import re

import altair as alt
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


# --- MAIN HEADER ---
st.title("Scanner Azioni — Analoghi Storici a 15 Sedute")
st.caption(
    "Confronta la configurazione tecnica attuale di ciascun titolo con i casi storici più simili "
    "e misura la frequenza di rendimenti >= +10% dopo 15 giorni di borsa."
)

OPZIONI_MERCATI = [
    "FTSE MIB Completo (40 titoli .MI)",
    "NASDAQ 100 (USA)",
    "S&P 500 Completo (500 titoli USA)",
    "Watchlist USA Rapida",
    "Personalizzata / Carica File",
]

# --- PANNELLO PARAMETRI NELLA SCHERMATA PRINCIPALE ---
with st.container(border=True):
    p_col1, p_col2, p_col3, p_col4 = st.columns([2.4, 1, 1.3, 1.1])

    with p_col1:
        mercati_selezionati = st.multiselect(
            "Paniere / Mercato",
            options=OPZIONI_MERCATI,
            default=["FTSE MIB Completo (40 titoli .MI)"],
        )

    with p_col2:
        period = st.selectbox(
            "Storico",
            options=["3y", "5y", "10y"],
            index=1,
        )

    with p_col3:
        k_neighbors = st.slider(
            "Analoghi storici (k)",
            min_value=10,
            max_value=60,
            value=30,
            step=5,
        )

    with p_col4:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        run_btn = st.button("Avvia analisi", type="primary", use_container_width=True)

    uploaded_tickers: list[str] = []
    if "Personalizzata / Carica File" in mercati_selezionati:
        uploaded_file = st.file_uploader(
            "Carica file .txt o .csv con i ticker",
            type=["txt", "csv"],
        )
        if uploaded_file is not None:
            content = uploaded_file.read().decode("utf-8", errors="ignore")
            uploaded_tickers = parse_tickers(content)
            st.caption(f"Caricati {len(uploaded_tickers)} ticker dal file.")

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

if run_btn:
    st.session_state["active_tickers"] = tuple(default_list)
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

        with st.expander("Filtri risultati", expanded=True):
            f_top1, f_top2, f_top3 = st.columns([1, 1, 1])
            mercati_disponibili = sorted(df_res["Mercato"].unique().tolist())
            qualita_disponibili = ["Alta", "Media", "Bassa"]
            rischio_disponibili = ["Basso", "Medio", "Alto"]

            with f_top1:
                filtro_mercati = st.multiselect(
                    "Mercato",
                    options=mercati_disponibili,
                    default=mercati_disponibili,
                )
            with f_top2:
                filtro_qualita = st.multiselect(
                    "Qualità Match",
                    options=qualita_disponibili,
                    default=qualita_disponibili,
                )
            with f_top3:
                filtro_rischio = st.multiselect(
                    "Profilo Rischio",
                    options=rischio_disponibili,
                    default=rischio_disponibili,
                )

            f_bot1, f_bot2, f_bot3 = st.columns([1, 1, 1])
            with f_bot1:
                min_prob = st.slider("Prob. minima >= +10% (%)", 0, 80, 0, step=5)
            with f_bot2:
                max_dist = st.slider("Dist. Media massima", 0.5, 5.0, 3.0, step=0.1)
            with f_bot3:
                min_p10 = st.slider("Rischio P10 minimo (%)", -40, 0, -40, step=2)

        mask = (
            df_res["Mercato"].isin(filtro_mercati)
            & df_res["Qualità Match"].isin(filtro_qualita)
            & df_res["Profilo Rischio"].isin(filtro_rischio)
        )
        if "Prob. >= +10%" in df_res.columns:
            mask &= df_res["Prob. >= +10%"] >= min_prob
        if "Dist. Media" in df_res.columns:
            mask &= df_res["Dist. Media"] <= max_dist
        if "Rischio P10" in df_res.columns:
            mask &= df_res["Rischio P10"] >= min_p10

        sort_cols = [c for c in ["Prob. >= +10%", "Rend. Mediano 15gg"] if c in df_res.columns]
        if sort_cols:
            df_filtered = df_res[mask].sort_values(
                by=sort_cols,
                ascending=[False] * len(sort_cols),
            )
        else:
            df_filtered = df_res[mask]

        col1, col2, col3 = st.columns(3)
        col1.metric("Titoli analizzati", len(df_res))
        col2.metric("Titoli dopo i filtri", len(df_filtered))
        top_ticker = df_filtered.iloc[0]["Ticker"] if not df_filtered.empty else "—"
        top_prob = (
            f"{df_filtered.iloc[0]['Prob. >= +10%']}%"
            if (not df_filtered.empty and "Prob. >= +10%" in df_filtered.columns)
            else "—"
        )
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

        column_config = {
            "Ticker": st.column_config.TextColumn("Ticker", width="small"),
            "Azienda": st.column_config.TextColumn("Azienda", width="medium"),
            "Mercato": st.column_config.TextColumn("Mercato", width="small"),
            "Profilo Rischio": st.column_config.TextColumn("Rischio", width="small"),
            "Qualità Match": st.column_config.TextColumn("Match", width="small"),
            "Prezzo": st.column_config.NumberColumn("Prezzo", format="%.2f"),
            "Prob. >= +10%": st.column_config.ProgressColumn(
                "Prob. >= +10%",
                help="Frequenza storica di rendimenti >= +10% dopo 15 sedute",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            ),
            "Rend. Medio 15gg": st.column_config.NumberColumn(
                "Rend. Medio 15gg", format="%+.2f%%"
            ),
            "Rend. Mediano 15gg": st.column_config.NumberColumn(
                "Rend. Mediano 15gg", format="%+.2f%%"
            ),
            "Rischio P10": st.column_config.NumberColumn(
                "Rischio P10", format="%+.2f%%"
            ),
            "Dist. Media": st.column_config.NumberColumn(
                "Dist. Media", format="%.2f"
            ),
        }

        st.dataframe(
            df_filtered[existing_cols_display],
            column_config=column_config,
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
            analog_df = detail_row["Analoghi"] if "Analoghi" in detail_row else None

            c1, c2 = st.columns([2, 1])

            with c1:
                if (
                    isinstance(analog_df, pd.DataFrame)
                    and not analog_df.empty
                    and {"Data", "Rend. 15gg (%)"}.issubset(analog_df.columns)
                ):
                    plot_df = analog_df.copy()
                    plot_df["Data_str"] = plot_df["Data"].astype(str)

                    rend_clean = (
                        plot_df["Rend. 15gg (%)"]
                        .astype(str)
                        .str.replace("%", "", regex=False)
                        .str.replace(",", ".", regex=False)
                        .str.strip()
                    )
                    plot_df["Rend_num"] = pd.to_numeric(rend_clean, errors="coerce")
                    plot_df = plot_df.dropna(subset=["Rend_num"])

                    plot_df["Esito"] = plot_df["Rend_num"].apply(
                        lambda x: "Target (>= +10%)"
                        if x >= 10
                        else ("Positivo (0%..+10%)" if x >= 0 else "Negativo (< 0%)")
                    )

                    y_min = min(-5.0, float(plot_df["Rend_num"].min()) * 1.1)
                    y_max = max(12.0, float(plot_df["Rend_num"].max()) * 1.1)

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
                                title="Rendimento a 15 sedute (%)",
                                scale=alt.Scale(domain=[y_min, y_max]),
                            ),
                            color=alt.Color(
                                "Esito:N",
                                title="Fascia rendimento",
                                scale=alt.Scale(
                                    domain=[
                                        "Target (>= +10%)",
                                        "Positivo (0%..+10%)",
                                        "Negativo (< 0%)",
                                    ],
                                    range=["#16a34a", "#3b82f6", "#dc2626"],
                                ),
                            ),
                            tooltip=[
                                alt.Tooltip("Data_str:N", title="Data"),
                                alt.Tooltip(
                                    "Rend_num:Q", title="Rend. 15gg (%)", format="+.2f"
                                ),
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
                        alt.Chart(pd.DataFrame({"y": [10.0]}))
                        .mark_rule(strokeDash=[2, 2], color="#22c55e")
                        .encode(y="y:Q")
                    )

                    chart = (bars + zero_line + target_line).properties(
                        height=340,
                        title=f"{selected_ticker} — Rendimenti a 15 sedute nei {len(plot_df)} analoghi",
                    )
                    st.altair_chart(chart, use_container_width=True)
                else:
                    st.info("Nessun dettaglio analoghi disponibile per questo titolo.")

            with c2:
                if isinstance(analog_df, pd.DataFrame) and not analog_df.empty:
                    table_analog = (
                        analog_df.sort_values("Rend. 15gg (%)", ascending=False)
                        if "Rend. 15gg (%)" in analog_df.columns
                        else analog_df
                    )
                    analog_col_cfg = {}
                    if "Rend. 15gg (%)" in table_analog.columns:
                        analog_col_cfg["Rend. 15gg (%)"] = st.column_config.NumberColumn(
                            "Rend. 15gg (%)", format="%+.2f%%"
                        )
                    st.dataframe(
                        table_analog,
                        column_config=analog_col_cfg,
                        use_container_width=True,
                        hide_index=True,
                        height=340,
                    )
        else:
            st.info(
                "Nessun titolo soddisfa i filtri attivi. Prova ad allargare "
                "i cursori nei filtri (Prob. minima, Dist. Media massima o Rischio P10)."
            )
else:
    st.info("Seleziona uno o più panieri qui sopra e clicca su **Avvia analisi**.")