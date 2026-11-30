#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
for t in tests/test_*.py; do echo "== $t"; python3 "$t" 2>&1 | grep -v "^[IWE]2026\|^[IWE]20" ; done
