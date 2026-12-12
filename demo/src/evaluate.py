"""Benchmark di ricerca (nessuna chiamata LLM, domande precalcolate), di risposta e Text2Cypher."""

from __future__ import annotations

import argparse
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import neo4j
from pydantic import BaseModel
from tqdm import tqdm

from src.config import CACHE_DIR, LLM_CONCURRENCY, RESULTS_DIR, read_json, tunable_snapshot, write_json
from src.dataset import (
    QueryItem,
    load_dev_queries,
    load_handwritten_queries,
    load_test_answer_queries,
    load_test_retrieval_queries,
)
from src.llm import generate, json_config, llm_cost_usd, usage_tokens
from src.retrievers import (
    RetrievalContext,
    RetrievalOutput,
    RetrievedChunk,
    answer_from_chunks,
    format_passages,
    build_all_systems,
    text2cypher,
)

Rows = dict[str, list[dict[str, Any]]]


def _norm(text: str) -> str:
    return " ".join(text.split())


def _mean(rows: list[dict[str, Any]], key: str, digits: int = 4) -> float:
    return round(sum(r[key] for r in rows) / len(rows), digits)


def source_filter_excludes_evidence(query_item: QueryItem, detected: list[str]) -> bool:
    """Il filtro per testata taglia fuori un fatto necessario (etichette del dataset o rilevamento)."""
    return bool(detected) and any(e.source not in detected for e in query_item.evidence_list)


def compute_retrieval_metrics(query_item: QueryItem, retrieved: list[RetrievedChunk]) -> dict[str, float]:
    """Fatti trovati, Tutti i fatti, Pulizia e Chunk restituiti; un fatto vale se sta intero in un chunk."""
    facts = [_norm(e.fact) for e in query_item.evidence_list]
    texts = [_norm(c.text) for c in retrieved]
    found = sum(any(f in t for t in texts) for f in facts)
    useful = sum(any(f in t for f in facts) for t in texts)
    return {
        "evidence_recall": found / len(facts),
        "all_hops_hit": float(found == len(facts)),
        "context_precision": useful / len(texts) if texts else 0.0,
        "num_chunks": float(len(texts)),
    }


def aggregate_retrieval_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Medie nel complesso e per tipo di domanda."""

    def avg(items: list[dict[str, Any]]) -> dict[str, float]:
        return {
            "count": len(items),
            "evidence_recall": _mean(items, "evidence_recall"),
            "all_hops_hit_rate": _mean(items, "all_hops_hit"),
            "context_precision": _mean(items, "context_precision"),
            "avg_chunks": _mean(items, "num_chunks", 2),
            "avg_latency_ms": _mean(items, "latency_ms", 1),
            "source_filter_excludes_evidence": _mean(items, "filter_excludes_evidence"),
        }

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[row["question_type"]].append(row)
    # Sulle null_query astenersi è la risposta corretta per tutti: nel totale gonfierebbe le "Corrette"
    answerable = [r for r in rows if r["question_type"] != "null_query"]
    return {"overall": avg(answerable), "by_type": {t: avg(items) for t, items in sorted(by_type.items())}}


def render_markdown_summary(summary_by_system: dict[str, Any]) -> str:
    """Una tabella per l'insieme e una per tipo di domanda (cioè per caso), pronte per le slide."""
    header = (
        "| Sistema | Domande | Fatti trovati (Evidence Recall) | Tutti i fatti (All-Hops Hit Rate) "
        "| Pulizia (Context Precision) | Chunk restituiti | Latenza media (ms) | Filtro esclude un fatto |\n"
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )

    def table(title: str, pick: Any, note: str = "") -> str:
        lines = [f"**{title}**", "", *([note, ""] if note else []), header]
        for name, data in summary_by_system.items():
            m = pick(data)
            lines.append(
                f"| {name} | {m['count']} | {m['evidence_recall']:.1%} | {m['all_hops_hit_rate']:.1%} | "
                f"{m['context_precision']:.1%} | {m['avg_chunks']:.2f} | {m['avg_latency_ms']:.1f} | "
                f"{m['source_filter_excludes_evidence']:.1%} |"
            )
        return "\n".join(lines)

    types = next(iter(summary_by_system.values()))["by_type"]
    tables = [table("Tutte le domande", lambda d: d["overall"])]
    tables += [table(t, lambda d, t=t: d["by_type"][t]) for t in types]
    return "\n\n".join(tables)


def _retrieve_all(queries: list[QueryItem], system_keys: list[str] | None) -> tuple[dict[str, str], dict[str, list[RetrievalOutput]]]:
    """Domanda per domanda su tutti i sistemi: il 4 e il 5 riusano la ricerca dell'1 e del 2."""
    ctx = RetrievalContext()
    try:
        systems = build_all_systems(ctx)
        keys = system_keys or list(systems)
        outputs: dict[str, list[RetrievalOutput]] = {k: [] for k in keys}
        for q in tqdm(queries, desc="Ricerca"):
            for k in keys:
                outputs[k].append(systems[k].retrieve(q.query))
        return {k: systems[k].system_name for k in keys}, outputs
    finally:
        ctx.close()


SPLIT_TITLES = {"test": "Domande di test", "dev": "Domande di prova"}


def _split_queries(split: str, test_loader: Any) -> list[QueryItem]:
    """Le domande di MultiHop-RAG più le nostre (casi 0 e 3), in entrambi gli split."""
    base = load_dev_queries() if split == "dev" else test_loader()
    return base + load_handwritten_queries("single_fact", "chain_query")


def _save_split(name: str, split: str, section: dict[str, Any], render: Any) -> None:
    """Un file per tipo di giro, una sezione per split: si riscrive solo quella appena girata."""
    path = RESULTS_DIR / f"{name}.json"
    data = read_json(path) if path.exists() else {}
    data[split] = section
    data = {s: data[s] for s in SPLIT_TITLES if s in data}
    write_json(path, data, indent=2)
    md = [f"## {SPLIT_TITLES[s]}\n\n{render(data[s]['summary'])}" for s in data]
    (RESULTS_DIR / f"{name}.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")


def run_retrieval_eval(split: str, system_keys: list[str] | None = None, limit: int | None = None) -> dict[str, Any]:
    queries = _split_queries(split, load_test_retrieval_queries)[:limit]
    names, outputs = _retrieve_all(queries, system_keys)

    details: Rows = {
        key: [
            {
                "query_id": q.query_id,
                "question_type": q.question_type,
                "latency_ms": out.latency_ms,
                "mentioned_sources": out.mentioned_sources,
                "filter_excludes_evidence": float(source_filter_excludes_evidence(q, out.mentioned_sources)),
                "retrieved": [c.chunk_id for c in out.chunks],
                **compute_retrieval_metrics(q, out.chunks),
            }
            for q, out in zip(queries, outs)
        ]
        for key, outs in outputs.items()
    }
    summary = {names[k]: aggregate_retrieval_results(rows) for k, rows in details.items()}
    section = {"config": tunable_snapshot(), "summary": summary, "details": details}
    _save_split("retrieval", split, section, render_markdown_summary)
    return summary


class JudgeScores(BaseModel):
    reason: str  # prima la motivazione, poi il verdetto
    faithfulness: bool
    answer_correctness: bool


# 2: il giudice vede testata e titolo come chi risponde (con la 1 "secondo The Verge" risultava inventato)
JUDGE_VERSION = 2


def _judge(query: QueryItem, answer: str, chunks: list[RetrievedChunk]) -> dict[str, Any]:
    expected = (
        "the archive has NO answer to this question: true ONLY if the system replied "
        "INSUFFICIENT_CONTEXT or said the passages are not enough."
        if query.question_type == "null_query"
        else f"true if the answer agrees with the expected answer: {query.answer!r}."
    )
    passages = format_passages(chunks)
    # Il giudice ragiona con il livello di default del modello, non con quello ridotto
    resp = generate(
        "Judge the answer of a RAG system on two boolean criteria.\n"
        "1) faithfulness: true ONLY if every claim in the answer is supported by the passages "
        "(an INSUFFICIENT_CONTEXT answer makes no claims, so it is faithful).\n"
        f"2) answer_correctness: {expected}\n\n"
        f"Question: {query.query}\nSystem answer: {answer}\n\nPassages:\n{passages}",
        json_config(JudgeScores, thinking_level=None),
    )
    scores = JudgeScores.model_validate_json(resp.text)
    return {
        "faithfulness": float(scores.faithfulness),
        "answer_correctness": float(scores.answer_correctness),
        "judge_reason": scores.reason,
        "judge_cost_usd": round(llm_cost_usd(*usage_tokens(resp)), 6),
        "judge_version": JUDGE_VERSION,
    }


def _answer_and_judge(query: QueryItem, out: RetrievalOutput) -> dict[str, Any]:
    gen = answer_from_chunks(query.query, out.chunks)
    return {
        "query_id": query.query_id,
        "question_type": query.question_type,
        "answer": gen.answer,
        "gold_answer": query.answer,
        "abstained": float(gen.answer.startswith("INSUFFICIENT_CONTEXT")),
        "answer_tokens_in": gen.input_tokens,
        "answer_tokens_out": gen.output_tokens,
        "answer_cost_usd": gen.cost_usd,
        "latency_ms": round(out.latency_ms + gen.latency_ms, 1),
        **_judge(query, gen.answer, out.chunks),
    }


ANSWERS_PROGRESS_PATH = CACHE_DIR / "answers_progress.jsonl"


def _load_answer_progress() -> dict[tuple[str, str], dict[str, Any]]:
    if not ANSWERS_PROGRESS_PATH.exists():
        return {}
    rows = (json.loads(line) for line in ANSWERS_PROGRESS_PATH.read_text(encoding="utf-8").splitlines() if line)
    return {(r["system"], r["query_id"]): r for r in rows}


def aggregate_answer_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def avg(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(items),
            "faithfulness": _mean(items, "faithfulness"),
            "answer_correctness": _mean(items, "answer_correctness"),
            # Astenersi è sempre "fedele": la fedeltà va letta insieme a questo numero
            "abstention_rate": _mean(items, "abstained"),
            "avg_answer_tokens_in": _mean(items, "answer_tokens_in", 0),
            "avg_answer_cost_usd": _mean(items, "answer_cost_usd", 6),
            "judge_cost_usd": round(sum(r["judge_cost_usd"] for r in items), 4),
            "avg_latency_ms": _mean(items, "latency_ms", 1),
        }

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[row["question_type"]].append(row)
    # Sulle null_query astenersi è la risposta corretta per tutti: nel totale gonfierebbe le "Corrette"
    answerable = [r for r in rows if r["question_type"] != "null_query"]
    return {"overall": avg(answerable), "by_type": {t: avg(items) for t, items in sorted(by_type.items())}}


def render_answer_summary(summary_by_system: dict[str, Any]) -> str:
    header = (
        "| Sistema | Domande | Fedeltà | Corrette | Astensioni | Token in | Costo risposta (\\$) "
        "| Costo giudice (\\$) | Latenza media (ms) |\n"
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )

    def table(title: str, pick: Any, note: str = "") -> str:
        lines = [f"**{title}**", "", *([note, ""] if note else []), header]
        for name, data in summary_by_system.items():
            m = pick(data)
            lines.append(
                f"| {name} | {m['count']} | {m['faithfulness']:.1%} | {m['answer_correctness']:.1%} | "
                f"{m['abstention_rate']:.1%} | {m['avg_answer_tokens_in']:.0f} | {m['avg_answer_cost_usd']:.4f} | "
                f"{m['judge_cost_usd']:.2f} | {m['avg_latency_ms']:.1f} |"
            )
        return "\n".join(lines)

    def null_note() -> str:
        nulls = [d["by_type"]["null_query"] for d in summary_by_system.values()]
        if all(m["abstention_rate"] == 1 and m["faithfulness"] == 1 for m in nulls):
            return (
                f"Domande senza risposta nell'archivio: tutti e {len(nulls)} i sistemi si astengono "
                f"{nulls[0]['count']} volte su {nulls[0]['count']}, nessuna invenzione."
            )
        return ""

    types = next(iter(summary_by_system.values()))["by_type"]
    tables = [table("Tutte le domande (escluse le null_query)", lambda d: d["overall"])]
    tables += [
        table(t, lambda d, t=t: d["by_type"][t], null_note() if t == "null_query" else "") for t in types
    ]
    return "\n\n".join(tables)


def run_answer_eval(split: str, system_keys: list[str] | None = None, limit: int | None = None) -> dict[str, Any]:
    """Ricerca in serie (tempi puliti), poi risposte e giudizi in parallelo, salvati uno per uno."""
    queries = _split_queries(split, load_test_answer_queries)[:limit]
    done = _load_answer_progress()
    def is_done(k: str, qid: str) -> bool:
        return done.get((k, qid), {}).get("judge_version") == JUDGE_VERSION

    todo = [q for q in queries if any(not is_done(k, q.query_id) for k in (system_keys or []))] or queries
    names, outputs = _retrieve_all(todo, system_keys)
    by_id = {k: dict(zip((q.query_id for q in todo), outs)) for k, outs in outputs.items()}
    lock = threading.Lock()

    def one(key: str, q: QueryItem) -> dict[str, Any] | None:
        if is_done(key, q.query_id):
            return done[key, q.query_id]
        out = by_id[key][q.query_id]
        try:
            if old := done.get((key, q.query_id)):  # risposta già pagata: si rifà solo il giudizio
                row = {**old, **_judge(q, old["answer"], out.chunks)}
            else:
                row = {"system": key, **_answer_and_judge(q, out)}
        except Exception as exc:  # resta fuori dal file: il prossimo giro la rifà
            tqdm.write(f"{key} {q.query_id}: fallita ({exc})")
            return None
        with lock, ANSWERS_PROGRESS_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    summary: dict[str, Any] = {}
    details: Rows = {}
    failed = 0
    with ThreadPoolExecutor(LLM_CONCURRENCY) as pool:
        for key in outputs:
            got = list(tqdm(pool.map(lambda q, k=key: one(k, q), queries), total=len(queries), desc=names[key]))
            rows = [r for r in got if r is not None]
            failed += len(got) - len(rows)
            details[key] = rows
            summary[names[key]] = aggregate_answer_results(rows)
    if failed:
        raise SystemExit(f"{failed} risposte fallite: rilancia lo stesso comando, rifà solo quelle.")
    _save_split("answers", split, {"config": tunable_snapshot(), "summary": summary, "details": details}, render_answer_summary)
    return summary


def _row_set(rows: list[dict[str, Any]]) -> set[frozenset[str]]:
    """Righe come insiemi di valori: nomi e ordine delle colonne possono cambiare."""

    def norm(v: Any) -> str:
        if isinstance(v, list):
            return json.dumps(sorted(norm(x) for x in v))
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return str(float(v))
        return str(v).strip().lower()

    return {frozenset(norm(v) for v in row.values()) for row in rows}


def run_text2cypher_eval() -> dict[str, Any]:
    """Caso 4: confronta le righe di Text2Cypher con quelle della query scritta a mano."""
    ctx = RetrievalContext()
    rows: list[dict[str, Any]] = []
    try:
        for q in tqdm(load_handwritten_queries("counting_query"), desc="Text2Cypher"):
            gold = _row_set(
                [r.data() for r in ctx.driver.execute_query(q.cypher_gold, routing_=neo4j.RoutingControl.READ).records]
            )
            try:
                res = text2cypher(ctx, q.query)
                pred, cypher, err = _row_set(res.cypher_rows), res.cypher_query, None
            except RuntimeError as exc:
                pred, cypher, err = set(), None, str(exc)
            rows.append(
                {
                    "query_id": q.query_id,
                    "query": q.query,
                    "generated_cypher": cypher,
                    "error": err,
                    "gold_rows": len(gold),
                    "row_recall": round(len(gold & pred) / len(gold), 4) if gold else float(not pred),
                    "exact_match": float(gold == pred),
                }
            )
    finally:
        ctx.close()
    summary = {"count": len(rows), "exact_match": _mean(rows, "exact_match"), "row_recall": _mean(rows, "row_recall")}
    write_json(RESULTS_DIR / "text2cypher_eval.json", {"summary": summary, "details": rows}, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark comparativo dei 7 sistemi.")
    parser.add_argument("--mode", choices=["retrieval", "answers", "text2cypher"], required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--systems", nargs="*", default=None, help="Chiavi dei sistemi da eseguire")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.mode == "retrieval":
        print(render_markdown_summary(run_retrieval_eval(args.split, args.systems, args.limit)))
    elif args.mode == "answers":
        print(json.dumps(run_answer_eval(args.split, args.systems, args.limit), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(run_text2cypher_eval(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
