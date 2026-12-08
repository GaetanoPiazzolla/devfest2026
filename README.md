# Beyond Naive RAG: Grounding LLMs with Knowledge Graphs and GraphRAG in Action

Codice e slide del talk presentato al **Google DevFest Bari 2026** (12 dicembre 2026) da
Gaetano Piazzolla e Fabio Montagna.

Il RAG basato solo sulla ricerca per vettori sbaglia quando la risposta è sparsa su più
articoli o va ricostruita seguendo un collegamento. Nel talk affianchiamo ai vettori un
Knowledge Graph costruito con un LLM e confrontiamo sette sistemi, dal RAG base al
GraphRAG con PageRank, sulle stesse domande.

## Cosa c'è nel repository

| Cartella | Contenuto |
| :-- | :-- |
| [`slides/`](slides/devfest-2026-graphrag.pdf) | Le slide del talk in PDF. |
| [`demo/`](demo) | Il codice della demo: costruzione del grafo, i sette sistemi di ricerca, benchmark, app Streamlit, Graph Explorer e server MCP. |
| [`mcp-folder/`](mcp-folder) | Cartella da cui lanciare l'agente collegato al server MCP: contiene solo le regole (`AGENTS.md`), così l'agente risponde con gli strumenti del server e non cercando nei file. |

## Provare la demo

Servono Python 3.13 con [`uv`](https://docs.astral.sh/uv/) e Docker.

```bash
cd demo
make setup         # dipendenze in .venv e file .env
make dataset       # scarica MultiHop-RAG in data/raw/
make up            # avvia Neo4j in Docker
make cache         # scarica il grafo già estratto (24 MB) in data/cache/
make load-cache    # carica il grafo in Neo4j
make explorer      # Graph Explorer su http://127.0.0.1:8000
make demo-offline  # app Streamlit con le risposte registrate
```

Fin qui non serve nessuna chiave. Per fare domande nuove (`make demo`, `make mcp`) serve
una `GEMINI_API_KEY` nel file `.env`.

Chi vuole ricostruire il grafo da zero usa `make build-graph` al posto di `make cache` e
`make load-cache`: chiama Gemini per estrarre entità e relazioni dai 253 articoli e nella
nostra misura costa circa 7,5 \$.

Tutti i passi, i benchmark e il server MCP sono descritti in
[`demo/README.md`](demo/README.md); le scelte di progetto sono in
[`demo/AGENTS.md`](demo/AGENTS.md) e i risultati in [`demo/evals/`](demo/evals).

## Dataset

La demo usa [MultiHop-RAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG): 609
articoli di notizie (settembre–dicembre 2023) e 2.556 domande. Usiamo i 253 articoli di
tecnologia e business. Il dataset non è incluso nel repository e si scarica con
`make dataset`.

## Licenza

Il codice è rilasciato con licenza [MIT](LICENSE). Le slide in `slides/` sono rilasciate
con licenza [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.it).

Gli estratti di articoli nei file di `demo/evals/` e in
`demo/data/cache/offline_responses.json` vengono da MultiHop-RAG e seguono la licenza del
dataset ([ODC-BY](https://opendatacommons.org/licenses/by/1-0/)). Cytoscape.js in
`demo/static/explorer/vendor/` è distribuito con la sua licenza MIT.
