"""Pagina Streamlit per il confronto dal vivo: RAG ottimizzato (8 chunk) contro GraphRAG con PageRank + RAG ottimizzato, GraphRAG con PageRank sulle catene (+ --offline)."""

from __future__ import annotations

import sys
from itertools import groupby
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import BUILD_COST_CACHE_PATH, EVALS_DIR, OFFLINE_CACHE_PATH, RESULTS_DIR, read_json
from src.dataset import load_handwritten_queries
from src.record_offline import order_comparison_presets, order_text2cypher_queries
from src.retrievers import RetrievalContext, answer_from_chunks, build_all_systems, pack_answer, text2cypher

SYSTEMS = {
    "rag_ottimizzato_pari_chunk": (
        "RAG ottimizzato, 8 chunk",
        "Budget 8 slot: 8 dal RAG ottimizzato + 0 dal grafo (senza Knowledge Graph)",
    ),
    "graphrag_pagerank_ottimizzato": (
        "GraphRAG con PageRank + RAG ottimizzato",
        "Budget 8 slot (ibrido): 5 riservati al RAG ottimizzato + 3 dal PageRank",
    ),
    "graphrag_pagerank": (
        "GraphRAG con PageRank",
        "Budget 8 slot (100% grafo): 0 dal RAG ottimizzato + 8 dal PageRank",
    ),
}
CHAIN_ONLY = "graphrag_pagerank"
PILOT_COST_PATH = EVALS_DIR / "build_cost_pilot.json"
HIGHER_IS_BETTER = {
    "Fatti trovati (Evidence Recall)",
    "Tutti i fatti (All-Hops Hit Rate)",
    "Pulizia (Context Precision)",
    "Corrette",
}
LOWER_IS_BETTER = {"Astensioni", "Latenza media (ms)", "Token in", "Costo risposta ($)", "Costo giudice ($)"}
BEST_STYLE = "background-color: rgba(52, 168, 83, 0.35)"
WORST_STYLE = "background-color: rgba(234, 67, 53, 0.35)"


@st.cache_data
def _json(path: Path, default: Any = None) -> Any:
    return read_json(path, default)


@st.cache_resource
def _pipeline() -> tuple[RetrievalContext, dict[str, Any]]:
    ctx = RetrievalContext()
    return ctx, build_all_systems(ctx)


def _compare_live(query: str, keys: list[str]) -> dict[str, Any]:
    systems = _pipeline()[1]
    entry = {}
    for key in keys:
        out = systems[key].retrieve(query)
        entry[key] = pack_answer(out, answer_from_chunks(query, out.chunks))
    return entry


def _render_system(key: str, payload: dict[str, Any]) -> None:
    title, badge = SYSTEMS[key]
    st.subheader(title)
    st.caption(badge)
    chunks = payload["chunks"]
    c1, c2, c3 = st.columns(3)
    ms = payload["latency_ms"]
    c1.metric("Latenza", f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms")
    c2.metric("Chunk", len(chunks))
    c3.metric("Testate", len({c["source"] for c in chunks}))
    if payload["mentioned_sources"]:
        st.caption("Filtro testate: " + ", ".join(payload["mentioned_sources"]))

    show = st.warning if payload["answer"].startswith("INSUFFICIENT_CONTEXT") else st.success
    show(payload["answer"])

    st.markdown("**Brani recuperati**")
    for idx, ch in enumerate(chunks, 1):
        origin = "Grafo" if ch["from_graph"] else "Ricerca iniziale"
        # In GraphRAG con PageRank tutti i punteggi sono PageRank, anche per i chunk non portati dal grafo
        score = (
            f"pageRank {ch['score']:.4f}" if ch["from_graph"] or key == CHAIN_ONLY else f"score {ch['score']:.2f}"
        )
        label = f"[{idx}] {ch['source']} — {ch['title'][:55]} ({origin}, {score})"
        with st.expander(label, expanded=bool(ch["hop_paths"])):
            if ch["hop_paths"]:
                st.info("Percorso nel grafo: " + " | ".join(ch["hop_paths"]))
            st.write(ch["text"])
            st.caption(ch["url"])


def _tab_compare(recorded: dict[str, Any], offline_mode: bool) -> None:
    presets = order_comparison_presets(recorded["comparisons"])
    chosen = st.selectbox("Esempi pronti per il talk", ["(Domanda personalizzata)", *presets])
    preset = presets.get(chosen, {})
    query = st.text_area("Domanda", value=preset.get("query", ""), height=80).strip()
    if preset.get("expected_answer"):
        st.caption(f"Risposta attesa: {preset['expected_answer']}")
    is_chain = preset.get("question_type") == "chain_query"
    with_7 = st.toggle(
        "Mostra anche variante 100% grafo: GraphRAG con PageRank (8 slot su 8 al PageRank)",
        disabled=not is_chain,
        help=(
            "Sull'anello mancante dare tutti gli 8 slot al PageRank (invece di riservarne 5 al RAG ottimizzato) "
            "recupera più passi intermedi (80% vs 71%), ma senza RAG ottimizzato perde copertura sul resto dell'archivio."
        ),
    )
    keys = [k for k in SYSTEMS if k != CHAIN_ONLY or (is_chain and with_7)]

    if st.button("Confronta", type="primary", disabled=not query):
        if offline_mode:
            recorded = next((v for v in presets.values() if v["query"].strip() == query), None)
            if recorded is None:
                st.error(
                    "Domanda non registrata (si registra con `make record-offline`). "
                    "Scegli un esempio pronto oppure disattiva la modalità offline."
                )
            st.session_state["comparison"] = recorded
        else:
            try:
                with st.spinner("Esecuzione su Neo4j e Gemini in corso..."):
                    st.session_state["comparison"] = _compare_live(query, keys)
            except Exception as exc:
                st.error(f"Errore esecuzione live: {exc}. Suggerimento: attiva la modalità offline.")

    # In session_state: il risultato resta sullo schermo quando si tocca un altro controllo
    if result := st.session_state.get("comparison"):
        shown = [k for k in keys if k in result]
        for col, key in zip(st.columns(len(shown)), shown):
            with col:
                _render_system(key, result[key])


def _tab_text2cypher(recorded: dict[str, Any], offline_mode: bool) -> None:
    st.markdown("Domande sull'intero archivio (conteggi, aggregazioni, incroci).")
    examples = order_text2cypher_queries([q.query for q in load_handwritten_queries("counting_query")])
    question = st.text_input("Domanda per Text2Cypher", value=st.selectbox("Esempio caso 4", examples))

    if st.button("Esegui Text2Cypher"):
        if offline_mode:
            st.session_state["t2c"] = recorded["text2cypher"].get(question)
            if st.session_state["t2c"] is None:
                st.error("Domanda Text2Cypher non registrata.")
        else:
            try:
                with st.spinner("Generazione Cypher ed esecuzione su Neo4j..."):
                    st.session_state["t2c"] = text2cypher(_pipeline()[0], question).model_dump()
            except Exception as exc:
                st.error(f"Errore Text2Cypher: {exc}")

    if res := st.session_state.get("t2c"):
        st.success(res["answer"])
        st.code(res["cypher_query"], language="cypher")
        st.dataframe(res["cypher_rows"], width="stretch")


def _highlight(col: pd.Series) -> list[str]:
    """Verde il migliore, rosso il peggiore; niente colore se la colonna non ha un verso o è tutta uguale."""
    values = pd.to_numeric(col.str.rstrip("%"), errors="coerce")
    if col.name not in HIGHER_IS_BETTER | LOWER_IS_BETTER or values.nunique() < 2:
        return [""] * len(col)
    best, worst = (values.max(), values.min()) if col.name in HIGHER_IS_BETTER else (values.min(), values.max())
    return [BEST_STYLE if v == best else WORST_STYLE if v == worst else "" for v in values]


def _markdown_table(lines: list[str]) -> pd.DataFrame:
    # \$ evita le formule nelle anteprime markdown, nel dataframe serve il $ semplice
    rows = [[c.strip().replace("\\$", "$") for c in line.strip().strip("|").split("|")] for line in lines]
    return pd.DataFrame(rows[2:], columns=rows[0])


def _show_markdown_with_tables(text: str) -> None:
    """Il testo come markdown, le tabelle come st.dataframe con migliore e peggiore colorati."""
    for is_table, group in groupby(text.splitlines(), key=lambda line: line.startswith("|")):
        lines = list(group)
        if is_table:
            st.dataframe(_markdown_table(lines).style.apply(_highlight), hide_index=True, width="stretch")
        elif block := "\n".join(lines).strip():
            # I titoli del file (##) vanno sotto quello della scheda (####)
            st.markdown(block.replace("## ", "##### "))


def _tab_benchmark() -> None:
    st.markdown("### Risultati del benchmark salvati (`evals/`)")
    for fname, label in (
        ("retrieval.md", "Giro di ricerca"),
        ("answers.md", "Giro di risposta (giudice LLM binario)"),
    ):
        if (RESULTS_DIR / fname).exists():
            st.markdown(f"#### {label}")
            _show_markdown_with_tables((RESULTS_DIR / fname).read_text(encoding="utf-8"))
    if data := _json(RESULTS_DIR / "text2cypher_eval.json"):
        st.markdown("#### Text2Cypher (caso 4)")
        st.dataframe(data["summary"], width="stretch")
    _build_cost_table()


def _build_cost_table() -> None:
    """Costo di ogni passo per il grafo intero, ai prezzi delle API di Gemini."""
    full, pilot = _json(BUILD_COST_CACHE_PATH), _json(PILOT_COST_PATH)
    if not (full and pilot):
        return
    # L'estrazione vera è stata fatta con Antigravity (0 token): si scala il giro di prova fatto con le API
    per_chunk = full["chunk_embeddings"]["chunks"] / pilot["chunk_embeddings"]["chunks"]
    per_pair = full["entity_resolution"]["candidate_pairs"] / pilot["entity_resolution"]["candidate_pairs"]
    rows = [
        ("Vettori dei chunk", pilot["chunk_embeddings"]["cost_usd"] * per_chunk),
        ("Estrazione di entità e relazioni", pilot["extraction"]["cost_usd"] * per_chunk),
        ("Vettori delle entità", full["entity_embeddings"]["cost_usd_this_run"]),
        ("Unione dei doppioni", pilot["entity_resolution"]["cost_usd_this_run"] * per_pair),
        ("Vettori delle relazioni", full["relation_embeddings"]["cost_usd_this_run"]),
    ]
    table = [{"Passo": n, "Costo ($)": round(c, 2)} for n, c in rows]
    table.append({"Passo": "Totale", "Costo ($)": round(sum(c for _, c in rows), 2)})
    st.markdown("### Costo di costruzione del grafo (253 articoli, 2.544 chunk)")
    st.dataframe(table, width="stretch", hide_index=True)
    st.caption("Prezzi del 14 novembre 2026: dal 1° gennaio 2027 l'estrazione costa il doppio.")


def main() -> None:
    st.set_page_config(page_title="Beyond Naive RAG — DevFest Bari 2026", layout="wide")
    st.title("Beyond Naive RAG: RAG ottimizzato vs GraphRAG")
    st.caption("Google DevFest Bari 2026 — Gaetano Piazzolla & Fabio Montagna")

    recorded = _json(OFFLINE_CACHE_PATH, {"comparisons": {}, "text2cypher": {}})
    with st.sidebar:
        offline_mode = st.toggle("Modalità offline", value="--offline" in sys.argv)
        st.markdown("---")
        st.markdown(
            "**Budget fisso: 8 slot per sistema**\n"
            "- **RAG ottimizzato, 8 chunk** (`8 + 0`): tutti gli 8 slot a vettori + parole chiave + reranker\n"
            "- **GraphRAG con PageRank + RAG ottimizzato** (`5 + 3`, ibrido): 5 slot al RAG ottimizzato + 3 al PageRank\n"
            "- **GraphRAG con PageRank** (`0 + 8`, solo anello mancante): tutti gli 8 slot al PageRank, zero RAG ottimizzato"
        )

    tab_compare, tab_cypher, tab_bench = st.tabs(
        ["Confronto live", "Caso 4 — Text2Cypher", "Benchmark e costi"]
    )
    with tab_compare:
        _tab_compare(recorded, offline_mode)
    with tab_cypher:
        _tab_text2cypher(recorded, offline_mode)
    with tab_bench:
        _tab_benchmark()


if __name__ == "__main__":
    main()
