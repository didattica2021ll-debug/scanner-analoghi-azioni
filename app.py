import pandas as pd
import streamlit as st
from scanner import scan_tickers

st.set_page_config(page_title="Scanner Analoghi Storici (+10% in 3 sett.)", layout="wide")

st.title("Scanner Azioni — Analoghi Storici a 15 Sedute")
st.caption(
    "Confronta la configurazione tecnica attuale di ciascun titolo con i casi storici più simili "
    "e misura la frequenza di rendimenti >= +10% dopo 15 giorni di borsa."
)

with st.sidebar:
    st.header("Parametri")
    mercato = st.radio(
        "Selezione rapida watchlist",
        ["Piazza Affari (.MI)", "USA", "Entrambi (Milano + USA)", "Personalizzata"],
    )

    milano_default = "ENI.MI, ENEL.MI, ISP.MI, UCG.MI, RACE.MI, STLAM.MI, LDO.MI, PRY.MI, G.MI, TEN.MI, STM.MI, MONC.MI"
    usa_default = "AAPL, MSFT, NVDA, AMD, AMZN, META, TSLA, JPM"

    if mercato == "Piazza Affari (.MI)":
        default_text = milano_default
    elif mercato == "USA":
        default_text = usa_default
    elif mercato == "Entrambi (Milano + USA)":
        default_text = f"{milano_default}, {usa_default}"
    else:
        default_text = "ENI.MI, ISP.MI, NVDA, AMD"

    tickers_input = st.text_area(
        "Ticker da analizzare (separati da virgola)",
        value=default_text,
        height=110,
    )

    period = st.selectbox("Storico da analizzare", ["3y", "5y", "10y"], index=1)
    k_neighbors = st.slider("Numero di analoghi storici (k)", min_value=10, max_value=80, value=30, step=5)

    avvia = st.button("Avvia analisi", type="primary", use_container_width=True)

if avvia:
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    if not tickers:
        st.warning("Inserisci almeno un ticker valido.")
    else:
        with st.spinner("Scaricamento dati e ricerca degli analoghi storici..."):
            import scanner as sc
            sc.K_NEIGHBORS = k_neighbors
            df_res = scan_tickers(tickers, period=period)
            st.session_state["scan_results"] = df_res

df_res = st.session_state.get("scan_results")

if df_res is not None:
    if df_res.empty:
        st.error("Nessun dato valido restituito. Controlla i ticker o la connessione.")
    else:
        top = df_res.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Top titolo per probabilità", f"{top['name']} ({top['ticker']})")
        c2.metric("Prob. storica >= +10% (15gg)", f"{top['prob_ge_10pct'] * 100:.1f}%")
        c3.metric("Rendimento mediano (15gg)", f"{top['median_ret_15d'] * 100:+.2f}%")

        view_df = df_res.copy()
        view_df["Prob. >= +10%"] = (view_df["prob_ge_10pct"] * 100).map("{:.1f}%".format)
        view_df["Rend. Medio 15gg"] = (view_df["avg_ret_15d"] * 100).map("{:+.2f}%".format)
        view_df["Rend. Mediano 15gg"] = (view_df["median_ret_15d"] * 100).map("{:+.2f}%".format)
        view_df["Rischio P10"] = (view_df["p10_ret_15d"] * 100).map("{:+.2f}%".format)
        view_df["Dist. Media"] = view_df["avg_dist"].map("{:.2f}".format)

        view_df = view_df.rename(
            columns={
                "ticker": "Ticker",
                "name": "Titolo",
                "n_analogs": "Analoghi",
            }
        )
        table_cols = [
            "Ticker",
            "Titolo",
            "Prob. >= +10%",
            "Rend. Medio 15gg",
            "Rend. Mediano 15gg",
            "Rischio P10",
            "Dist. Media",
            "Analoghi",
        ]
        view_df = view_df[table_cols]

        st.subheader("Classifica titoli (clicca su una riga per aprire il grafico)")
        event = st.dataframe(
            view_df,
            use_container_width=True,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
        )

        selected_rows = event.selection.rows if event and event.selection else []
        default_idx = selected_rows[0] if selected_rows else 0

        options = list(range(len(df_res)))
        chosen_idx = st.selectbox(
            "Titolo visualizzato nel grafico",
            options=options,
            index=default_idx,
            format_func=lambda i: f"{df_res.iloc[i]['ticker']} — {df_res.iloc[i]['name']}",
        )

        row_sel = df_res.iloc[chosen_idx]
        st.divider()
        st.subheader(f"Grafico — {row_sel['name']} ({row_sel['ticker']})")

        m1, m2, m3 = st.columns(3)
        m1.metric("Rend. Mediano 15gg", f"{row_sel['median_ret_15d'] * 100:+.2f}%")
        m2.metric("Rischio P10 (15gg)", f"{row_sel['p10_ret_15d'] * 100:+.2f}%")
        m3.metric("Distanza media analoghi", f"{row_sel['avg_dist']:.2f}")

        col_chart1, col_chart2 = st.columns([2, 1])

        with col_chart1:
            st.caption("Prezzo di chiusura e medie mobili (SMA 20 e SMA 50)")
            st.line_chart(row_sel["price_history"], height=340)

        with col_chart2:
            st.caption("Rendimenti a 15 giorni (%) nei casi analoghi")
            bins = pd.cut(row_sel["analog_rets_pct"], bins=8)
            dist = bins.value_counts().sort_index()
            dist_df = pd.DataFrame({"Casi": dist.values}, index=[str(b) for b in dist.index])
            st.bar_chart(dist_df, height=340)

        csv_data = view_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Scarica risultati in CSV",
            data=csv_data,
            file_name="scanner_analoghi_15gg.csv",
            mime="text/csv",
        )