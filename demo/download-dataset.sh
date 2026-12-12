#!/usr/bin/env bash
# Scarica MultiHop-RAG in data/raw/ (salta i file già presenti; --force li riscarica).
set -euo pipefail

BASE_URL="https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main"
DEST="$(cd "$(dirname "$0")" && pwd)/data/raw"
FORCE="${1:-}"

# nome remoto -> nome locale
FILES=("corpus.json:corpus.json" "MultiHopRAG.json:queries.json")

mkdir -p "$DEST"
for pair in "${FILES[@]}"; do
  remote="${pair%%:*}"; local_name="${pair##*:}"
  if [[ -s "$DEST/$local_name" && "$FORCE" != "--force" ]]; then
    echo "già presente: $local_name"
    continue
  fi
  echo "scarico: $remote -> $local_name"
  curl -fL --progress-bar -o "$DEST/$local_name.tmp" "$BASE_URL/$remote"
  mv "$DEST/$local_name.tmp" "$DEST/$local_name"
done

# 100 domande di prova (tecnologia e business), estratte a caso con seme fisso
python3 - "$DEST" <<'EOF'
import json, random, sys

dest = sys.argv[1]
keep = {"technology", "business"}
queries = json.load(open(f"{dest}/queries.json"))
pool = [q for q in queries
        if q["evidence_list"] and all(e["category"] in keep for e in q["evidence_list"])]
dev = random.Random(42).sample(pool, 100)
json.dump(dev, open(f"{dest}/queries_dev.json", "w"), ensure_ascii=False, indent=2)
print(f"domande di prova: {len(dev)} su {len(pool)} -> queries_dev.json")
EOF
ls -lh "$DEST"
