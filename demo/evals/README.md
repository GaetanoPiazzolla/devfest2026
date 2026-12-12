# evals

Risultati del benchmark: li scrivono i comandi `make eval-*` e la scheda "Benchmark" di
`make demo` li legge da qui. Le domande scritte a mano stanno in
`data/queries_handwritten.json`.

## File

| File | Cosa contiene | Chi lo crea | Chiamate a Gemini |
| :-- | :-- | :-- | :-- |
| `retrieval.{md,json}` | Ricerca dei 7 sistemi e dei 2 controlli a 8 chunk. Sezioni: `test` (1.281 domande, i numeri da mostrare) e `dev` (100 domande di prova, per regolare i parametri). In tutte e due ci sono anche le nostre 14 domande (casi 0 e 3). | `make eval-retrieval`, `make eval-dev` | no |
| `answers.{md,json}` | Risposte scritte da Gemini sui chunk di ogni sistema, con il voto di un LLM giudice. 200 domande di test più le nostre 14. | `make eval-answers` | sì |
| `text2cypher_eval.json` | Caso 4: la query Cypher di Gemini confrontata con la nostra (`cypher_gold`). | `make eval-text2cypher` | sì |
| `no_source_filter/` | Gli stessi file senza filtro per testata. | `SOURCE_FILTER=0 make ...` | |

Ogni giro riscrive per intero la propria sezione (`test` o `dev`) e lascia com'è l'altra.
Se lo lanci su una parte soltanto, la sezione resta con i risultati parziali: rilancia il
giro completo prima di mostrare i numeri. Per lanciarlo su una parte:

```bash
uv run python -m src.evaluate --mode retrieval --split dev --limit 10      # prime 10 domande
uv run python -m src.evaluate --mode retrieval --split dev --systems rag_base
```

Le risposte già pagate restano in `data/cache/answers_progress.jsonl`: rilanciare il giro
completo le riusa.

I `.md` sono le tabelle da leggere; i `.json` hanno anche i parametri usati (`config`) e
il dettaglio domanda per domanda (`details`).

Le righe *RAG base, 8 chunk* e *RAG ottimizzato, 8 chunk* sono controlli senza grafo: la
stessa ricerca dei sistemi 1 e 2 portata a 8 chunk, per confrontare i GraphRAG a parità
di chunk.

## Colonne della ricerca

Un fatto è una frase dell'articolo che contiene la risposta: è "trovato" se sta intero
in uno dei chunk restituiti.

| Colonna | Significato |
| :-- | :-- |
| Fatti trovati (Evidence Recall) | Media, per domanda, dei fatti trovati sul totale. |
| Tutti i fatti (All-Hops Hit Rate) | Domande in cui il sistema trova tutti i fatti. |
| Pulizia (Context Precision) | Chunk che contengono un fatto, sul totale dei chunk restituiti. |
| Chunk restituiti | Quanti chunk passa il sistema all'LLM (5 per il RAG, 8 per il GraphRAG, fino a 30 per il grafo senza filtri). |
| Latenza media | Tempo della ricerca, senza risposta. |
| Filtro esclude un fatto | Domande in cui il filtro per testata scarta un articolo che serviva. |

## Colonne delle risposte e di Text2Cypher

- `answer_correctness`: la risposta coincide con quella attesa (voto del giudice).
- `faithfulness`: ogni affermazione è sostenuta dai chunk; va letta con
  `abstention_rate`, perché chi si astiene è sempre fedele.
- `exact_match`: le righe di Text2Cypher sono identiche a quelle della nostra query.
- `row_recall`: quante delle nostre righe ha trovato anche Text2Cypher.
