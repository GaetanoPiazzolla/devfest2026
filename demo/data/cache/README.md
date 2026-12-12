# data/cache

Tutto quello che costa chiamate a Gemini (o lavoro di un agente) finisce qui, così si
calcola una volta sola. Da questi file `make load-cache` ricarica Neo4j in pochi secondi.

I file li creano i comandi indicati nelle tabelle.

## Costruzione del grafo

| File | Cosa contiene | Chi lo crea |
| :-- | :-- | :-- |
| `chunks.json` | I 2.544 chunk dei 253 articoli, ognuno con il suo vettore (`embedding`). Sono i vettori usati dalla ricerca per somiglianza. | `make chunks` |
| `extractions.jsonl` | Una riga per chunk: entità (nome, tipo, descrizione) e relazioni estratte. I token sono a 0 perché l'estrazione è stata fatta con Antigravity, non con le API. | `make extract` (qui: Antigravity) |
| `extractions.orig.jsonl` | Copia dell'estrazione originale, prima di convertire le relazioni `SUED` in `SUED_BY` (freccia girata). Il codice non la legge. | a mano |
| `shuffled_chunk_ids.json` | Ordine casuale dei chunk (seed 42, gruppi da 20) usato per dividere l'estrazione in Antigravity. Il codice non lo legge. | script esterno |
| `entity_vectors.npz` | Un vettore per ogni gruppo di nomi (6.785), con id del gruppo e testo da cui è calcolato. Serve solo a trovare le coppie di possibili doppioni. | `make entity-vectors` |
| `entity_resolution.json` | `decisions`: per ogni coppia candidata, se è la stessa entità. `group_to_entity` e `entities`: le entità finali (6.046) con nome, alias e descrizione. | `make er-import` + `make resolve` |
| `build_cost.json` | Token, costi e tempi di ogni passo. | ogni passo |

## Unione dei doppioni con Antigravity

Il giudizio "questi due nomi sono la stessa entità?" l'ha dato un agente invece delle
API (flusso completo nel README della demo).

| File | Cosa contiene | Chi lo crea |
| :-- | :-- | :-- |
| `er_tasks/RULES.md` | Le regole del giudizio, prese dal prompt di `make resolve`. | `make er-export` |
| `er_tasks/batch_NNN.json` | 69 file da 50 ancore: ogni ancora è un nome con i suoi 1–5 candidati simili da giudicare. | `make er-export` |
| `er_answers/batch_NNN.json` | Le risposte dell'agente: `{"<anchor_id>": [numeri dei candidati uguali]}`. | Antigravity |

`make er-import` legge le risposte, le controlla e le scrive come `decisions` in
`entity_resolution.json`. Dopo, `make resolve` non chiama Gemini.

## Domande e demo

| File | Cosa contiene | Chi lo crea |
| :-- | :-- | :-- |
| `queries.json` | Per ogni domanda: il suo vettore e le testate che cita (self-querying). Così i giri di ricerca non chiamano Gemini. | `make queries` |
| `offline_responses.json` | Risposte vere registrate per la demo offline (`make demo-offline`). | `make record-offline` |
| `pilot/` | Stessi file per il giro di prova su 16 articoli. | `PILOT=5 make ...` |
