# Demo: RAG classico contro GraphRAG (DevFest Bari 2026)

Demo comparativa del talk **"Beyond Naive RAG: Grounding LLMs with Knowledge Graphs and GraphRAG in Action"**.

## Prerequisiti

- Python 3.13 + `uv`
- Docker (per Neo4j `2026.10`)
- Una chiave `GEMINI_API_KEY` 

## Avvio rapido

1. **Prepara ambiente Python e dataset**:
   ```bash
   make setup
   make dataset
   ```
   Modifica `.env` inserendo la tua `GEMINI_API_KEY`.

2. **Avvia Neo4j**:
   ```bash
   make up
   ```

3. **Costruisci il Knowledge Graph (una volta sola, salvato in `data/cache/`)**:
   ```bash
   make schema            # Passo 1: LLM propone modifiche allo schema_base prendendo 25 articoli campione -> data/schema.json
   make chunks            # Passo 2: chunk e vettori
   make extract           # Passo 3: entità e relazioni da ogni chunk
   make entity-vectors    # Passo 4a: crea vettori entità per trovare i possibili doppioni
   make resolve           # Passo 4b: unione dei doppioni. si puo' fare anche senza chiamate API, guarda scripts/README.md
   make relation-vectors  # Passo 4c: vettori delle relazioni (sistemi 6 e 7)
   make load-cache        # Passo 5: carica tutto in Neo4j
   ```
   `make build-graph` è la scorciatoia che fa i passi 2-5 con la strada A.
   `make load-cache` da solo ricarica Neo4j in pochi secondi dai file in `data/cache/`.

4. **Esegui i benchmark**:
   ```bash
   make queries           # Una volta: vettore e salva le testate citate di tutte le domande per il filtro testate (self-querying)
   make eval-dev          # Giro di ricerca sulle 100 domande di prova + le 14 nostre (0 chiamate LLM)
   make eval-retrieval    # Giro di ricerca sulle 1.281 domande di test + le 14 nostre
   make eval-answers      # Giro di risposta sulle 200 domande campionate + le 14 nostre
   make eval-text2cypher  # Caso 4: Text2Cypher contro le query scritte a mano
   ```

5. **Demo dal vivo sul palco (Streamlit) / Server MCP**:
   ```bash
   make demo              # RAG ottimizzato (8 chunk) contro Sistema 6 dal vivo + Text2Cypher
   make record-offline    # Registra risposte vere per la modalità --offline
   make demo-offline      # Modalità offline (zero rete / fallback)
   make mcp               # Server MCP su http://localhost:8765/mcp
   ```

6. **Senza filtro per testata (`SOURCE_FILTER=0`)**: anteposto a un comando di eval, spegne
   il self-querying per tutti i sistemi e salva i risultati in `evals/no_source_filter/`:
   ```bash
   SOURCE_FILTER=0 make eval-dev
   ```

7. **Test automatici offline**:
   ```bash
   make test
   ```
