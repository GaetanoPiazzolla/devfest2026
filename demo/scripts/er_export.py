"""Prepara le coppie candidate della entity resolution in batch da far giudicare a un agente (es. Antigravity)."""

import json

from src.config import CACHE_DIR, ENTITY_RESOLUTION_CACHE_PATH, read_json, write_json
from src.entity_resolution import _MATCH_PROMPT, _describe, build_groups, candidate_pairs, entity_vectors
from src.kg_builder import _load_extractions

TASKS_DIR = CACHE_DIR / "er_tasks"
ANSWERS_DIR = CACHE_DIR / "er_answers"
BATCH_SIZE = 50

# Le regole del prompt di make resolve, senza ancora e candidati
RULES = _MATCH_PROMPT.split("Anchor:")[0].replace("{etype}", "entity").strip()


def main() -> None:
    decisions = read_json(ENTITY_RESOLUTION_CACHE_PATH, {}).get("decisions", {})
    groups = build_groups(_load_extractions())
    gids = list(groups)
    vectors, _ = entity_vectors(groups)
    pairs = candidate_pairs(gids, [groups[g].etype for g in gids], vectors)

    # Stesso filtro di _judge_pairs: solo le coppie senza decisione
    todo = {a: [b for b in bs if f"{a}||{b}" not in decisions] for a, bs in pairs.items()}
    items = [
        {
            "anchor_id": a,
            "type": groups[a].etype,
            "anchor": _describe(groups[a]),
            "candidates": {str(i): _describe(groups[c]) for i, c in enumerate(bs, 1)},
            "candidate_ids": bs,
        }
        for a, bs in todo.items() if bs
    ]  # fmt: skip

    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    ANSWERS_DIR.mkdir(parents=True, exist_ok=True)
    for old in TASKS_DIR.glob("batch_*.json"):
        old.unlink()
    n_batches = 0
    for start in range(0, len(items), BATCH_SIZE):
        n_batches += 1
        write_json(TASKS_DIR / f"batch_{n_batches:03d}.json", items[start : start + BATCH_SIZE], indent=1)
    (TASKS_DIR / "RULES.md").write_text(RULES + "\n", encoding="utf-8")

    print(json.dumps({
        "name_groups": len(groups),
        "candidate_pairs": sum(len(bs) for bs in pairs.values()),
        "pairs_to_judge": sum(len(i["candidate_ids"]) for i in items),
        "anchors": len(items),
        "batches": n_batches,
        "tasks_dir": str(TASKS_DIR),
        "answers_dir": str(ANSWERS_DIR),
    }, indent=2))  # fmt: skip


if __name__ == "__main__":
    main()
