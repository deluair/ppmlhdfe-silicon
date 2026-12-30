#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Checking zero .github/workflows..."
if [[ -d ".github/workflows" ]]; then
    echo "ERROR: .github/workflows must not exist (CI is strictly local)." >&2
    exit 1
fi

echo "[2/6] Emitting build/silicon_ppmlhdfe..."
mkdir -p build
PYTHONPATH=. python3 silicon/kernel_ppmlhdfe.py
codesign -vvv build/silicon_ppmlhdfe

echo "[3/6] Compiling matched C -O3 and Multi-Core C baselines..."
clang -O3 -mcpu=native -lm baselines/c/ppmlhdfe.c -o build/c_ppmlhdfe
clang -O3 -mcpu=native -pthread -lm baselines/c/ppmlhdfe_mt.c -o build/c_ppmlhdfe_mt

echo "[4/6] Running ruff check..."
uvx ruff check silicon/ baselines/python/ benchmarks/ scripts/ tests/

echo "[5/6] Running pytest (binary hygiene + 17-digit Stata ppmlhdfe parity)..."
PYTHONPATH=. uv run --with pytest pytest -q

echo "[6/6] Verifying data/manifest.json SHA-256 receipts..."
python3 - <<'EOF'
import hashlib
import json
import pathlib
import sys

manifest = json.loads(pathlib.Path("data/manifest.json").read_text(encoding="utf-8"))
for entry in manifest["files"]:
    path = pathlib.Path(entry["file"])
    if not path.is_file():
        print(f"ERROR: Missing manifest file {path}", file=sys.stderr)
        sys.exit(1)
    if path.stat().st_size != entry["size_bytes"]:
        print(f"ERROR: Size mismatch for {path}", file=sys.stderr)
        sys.exit(1)
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        print(f"ERROR: SHA-256 mismatch for {path}", file=sys.stderr)
        sys.exit(1)
print(f"Verified {len(manifest['files'])} dataset manifest SHA-256 receipts.")
EOF

echo "ALL 6 GATES PASSED."
