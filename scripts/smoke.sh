#!/usr/bin/env bash
set -euo pipefail

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

go build -o "$TMP_DIR/rrfknit" ./cmd/rrfknit

"$TMP_DIR/rrfknit" version | grep -q "rrfknit v"

"$TMP_DIR/rrfknit" demo --html "$TMP_DIR/rrf.html" > "$TMP_DIR/demo.txt"
grep -q "Winner" "$TMP_DIR/demo.txt"
grep -q "Lift vs Best" "$TMP_DIR/demo.txt"
grep -q "<svg" "$TMP_DIR/rrf.html"

echo "smoke test passed"
