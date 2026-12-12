"""Converte le risposte dell'agente in decisioni dentro entity_resolution.json, pronte per make resolve."""

import json

from src.config import ENTITY_RESOLUTION_CACHE_PATH, read_json, write_json

from scripts.er_export import ANSWERS_DIR, TASKS_DIR


def _check(item: dict, answer: object) -> str | None:
    if not isinstance(answer, list) or not all(isinstance(x, int) for x in answer):
        return "non è una lista di numeri"
    if bad := [x for x in answer if not 1 <= x <= len(item["candidate_ids"])]:
        return f"numeri fuori intervallo {bad}"
    return None


def main() -> None:
    current = read_json(ENTITY_RESOLUTION_CACHE_PATH, {})
    decisions: dict[str, bool] = current.get("decisions", {})
    imported, missing_files, problems = 0, [], []

    for task_path in sorted(TASKS_DIR.glob("batch_*.json")):
        answer_path = ANSWERS_DIR / task_path.name
        if not answer_path.exists():
            missing_files.append(task_path.name)
            continue
        try:
            answers = json.loads(answer_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            problems.append(f"{task_path.name}: JSON non valido ({exc})")
            continue
        for item in read_json(task_path):
            a = item["anchor_id"]
            if a not in answers:
                problems.append(f"{task_path.name}: manca {a}")
                continue
            if err := _check(item, answers[a]):
                problems.append(f"{task_path.name}: {a} {err}")
                continue
            same = set(answers[a])
            for i, c in enumerate(item["candidate_ids"], 1):
                decisions[f"{a}||{c}"] = i in same
                imported += 1

    write_json(ENTITY_RESOLUTION_CACHE_PATH, {**current, "decisions": decisions}, indent=1)
    print(f"Decisioni importate: {imported} (totale in cache: {len(decisions)})")
    if missing_files:
        print(f"Batch senza risposta ({len(missing_files)}): {', '.join(missing_files)}")
    if problems:
        print(f"Problemi ({len(problems)}), da rifare:")
        print("\n".join(f"  {p}" for p in problems))


if __name__ == "__main__":
    main()
