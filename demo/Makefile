.PHONY: setup dataset up down stop schema chunks extract entity-vectors er-export er-import resolve relation-vectors load-cache build-graph queries eval-dev eval-retrieval eval-answers eval-text2cypher record-offline demo demo-offline explorer mcp test

# Senza filtro per testata (self-querying): `SOURCE_FILTER=0 make eval-dev`, risultati in
# evals/no_source_filter.

# Installa le dipendenze in .venv e crea .env da .env.example
setup:
	uv sync --python 3.13
	@test -f .env || cp .env.example .env

# Scarica il dataset in data/raw/
dataset:
	./download-dataset.sh

# Avvia Neo4j in Docker
up:
	docker compose up -d

# Ferma e rimuove i container
down:
	docker compose down

# Interrompe build, eval o record-offline in corso
stop:
	@pkill -f "python -m src\.(kg_builder|queries|evaluate|record_offline)" && echo "fermato" || echo "niente da fermare"

# I cinque passi del grafo; le chiamate già fatte restano in cache e non si ripagano

# data/schema.json: tipi di entità e relazioni proposti da Gemini
schema:
	uv run python -m src.kg_builder --step schema

# data/cache/chunks.json: articoli spezzati in chunk con i loro vettori
chunks:
	uv run python -m src.kg_builder --step chunks

# data/cache/extractions.jsonl: entità e relazioni estratte da ogni chunk
extract:
	uv run python -m src.kg_builder --step extract

# data/cache/entity_vectors.npz: vettori delle entità per trovare i possibili doppioni
entity-vectors:
	uv run python -m src.kg_builder --step entity-vectors

# data/cache/er_tasks/: coppie di possibili doppioni da far giudicare a un agente (es. Antigravity) invece delle chiamate API di make resolve
er-export: entity-vectors
	uv run python -m scripts.er_export

# Risposte in data/cache/er_answers/ -> decisioni in entity_resolution.json (poi make resolve)
er-import:
	uv run python -m scripts.er_import

# data/cache/entity_resolution.json: quali entità doppie unire
resolve:
	uv run python -m src.kg_builder --step resolve

# data/cache/relation_vectors.npz: vettori delle relazioni, da cui partono i sistemi 6 e 7
relation-vectors:
	uv run python -m src.kg_builder --step relation-vectors

# Carica il grafo in Neo4j dalla cache, 0 chiamate a Gemini
load-cache:
	uv run python -m src.kg_builder --step load

# Script che include TUTTI i passi fino al grafo caricato in Neo4j
build-graph: chunks extract entity-vectors resolve relation-vectors load-cache

# data/cache/queries.json: vettore e testate citate di ogni domanda
queries:
	uv run python -m src.queries

# evals/retrieval.{json,md}, sezione dev: retrieval sulle domande di prova e sulle nostre
eval-dev: queries
	uv run python -m src.evaluate --mode retrieval --split dev

# evals/retrieval.{json,md}, sezione test: retrieval sulle domande di test e sulle nostre
eval-retrieval: queries
	uv run python -m src.evaluate --mode retrieval --split test

# evals/answers.{json,md}: risposte e voti del giudice (200 domande di test e le nostre)
eval-answers: queries
	uv run python -m src.evaluate --mode answers --split test

# evals/text2cypher_eval.json: query Cypher generate da Gemini
eval-text2cypher:
	uv run python -m src.evaluate --mode text2cypher

# data/cache/offline_responses.json: risposte registrate per la demo offline
record-offline: queries
	uv run python -m src.record_offline

# Avvia la demo Streamlit con chiamate vere
demo:
	uv run streamlit run app.py

# Avvia la demo Streamlit con le risposte registrate
demo-offline:
	uv run streamlit run app.py -- --offline

# Avvia il Graph Explorer interattivo offline su http://127.0.0.1:8000
explorer:
	uv run python graph_explorer.py

# Avvia il server MCP su http://localhost:8765/mcp
mcp:
	uv run python -m src.mcp_server

# Lancia i test
test:
	uv run pytest -v
