# Unione dei doppioni con un agente

È la strada B del passo 4b nel [README](../README.md): il giudizio "sono la stessa entità?"
lo dà un agente dell'IDE (es. Antigravity) e non Gemini via API. Si risparmia la
chiamata che `make resolve` fa per ogni entità con candidati.

I comandi si lanciano da `demo/`, dopo `make extract`:

```bash
make er-export   # vettori entità + coppie candidate in data/cache/er_tasks/ (batch_NNN.json + RULES.md)
# l'agente scrive le risposte in data/cache/er_answers/batch_NNN.json (prompt sotto)
make er-import   # controlla le risposte e le salva come decisioni in entity_resolution.json
make resolve     # trova le decisioni già pronte: 0 chiamate a Gemini
```

Poi si prosegue con `make relation-vectors` e `make load-cache`.

## Come sono fatti i batch

- ogni coppia candidata (es. Gaza / Gaza Strip) va sotto uno solo dei due nomi, il
  primo in ordine alfabetico: è l'**ancora**, con i suoi 1–5 candidati. Così ogni
  coppia si giudica una volta sola;
- ogni batch ha 50 ancore (`BATCH_SIZE` in `er_export.py`), nell'ordine di
  `extractions.jsonl`: non sono raggruppate per argomento, quindi nomi simili
  (Gaza, Gaza City, Northern Gaza) possono stare in batch diversi;
- non è un problema: `make resolve` unisce le decisioni di tutti i batch insieme, e
  A = B in un batch più B = C in un altro diventano un solo nodo.

Le risposte hanno la forma `{"<anchor_id>": [numeri dei candidati uguali]}`.

`make er-import` si può lanciare a lavoro parziale: elenca i batch mancanti o con
errori, da ridare all'agente.

## Il prompt da dare all'agente

```text
Lavora nella cartella demo/data/cache/.

Devi fare entity resolution su un knowledge graph di notizie. Leggi prima er_tasks/RULES.md:
sono le regole per decidere se due nomi indicano la stessa entità reale.

In er_tasks/ ci sono file batch_NNN.json. Ognuno è una lista di elementi con:
- anchor_id: id dell'ancora
- anchor: nome, varianti e descrizione dell'ancora
- candidates: candidati numerati da "1" in su, stesso formato

Per ogni batch, in ordine:
1. Salta il batch se esiste già er_answers/batch_NNN.json.
2. Per ogni elemento decidi quali candidati sono la STESSA entità dell'ancora, seguendo RULES.md.
   Nel dubbio, non sono la stessa.
3. Scrivi er_answers/batch_NNN.json (stesso nome del batch), un solo oggetto JSON:
   { "<anchor_id>": [numeri dei candidati uguali], ... }
   Ogni anchor_id del batch deve esserci; lista vuota [] se nessun candidato è uguale.

Regole importanti:
- Giudica tu ogni coppia leggendo nomi e descrizioni. NON scrivere script, euristiche o
  confronti automatici di stringhe: serve il tuo giudizio.
- Non modificare nessun altro file.
- Procedi un batch alla volta finché non li hai fatti tutti, poi dimmi quanti ne hai scritti.
```
