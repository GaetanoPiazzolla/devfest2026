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

Servono Python 3.13 con [`uv`](https://docs.astral.sh/uv/), Docker e una `GEMINI_API_KEY`.

```bash
cd demo
make setup         # dipendenze in .venv e file .env (inserisci qui la GEMINI_API_KEY)
make dataset       # scarica MultiHop-RAG in data/raw/
make up            # avvia Neo4j in Docker
make schema        # Gemini propone lo schema del grafo in data/schema.json
make build-graph   # costruisce il grafo e lo carica in Neo4j
make demo          # app Streamlit con il confronto dal vivo
```

Il repository contiene solo il codice: schema, grafo e risultati del benchmark si
ricreano con questi comandi. `make build-graph` chiama Gemini per estrarre entità e
relazioni dai 253 articoli: nella nostra misura costa circa 7,5 \$.

Tutti i passi, i benchmark, il Graph Explorer e il server MCP sono descritti in
[`demo/README.md`](demo/README.md).

## Dataset

La demo usa [MultiHop-RAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG): 609
articoli di notizie (settembre–dicembre 2023) e 2.556 domande. Usiamo i 253 articoli di
tecnologia e business. Il dataset non è incluso nel repository e si scarica con
`make dataset`.

## Licenza

Il codice è rilasciato con licenza [MIT](LICENSE). Le slide in `slides/` sono rilasciate
con licenza [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.it).
Cytoscape.js in `demo/static/explorer/vendor/` è distribuito con la sua licenza MIT.
