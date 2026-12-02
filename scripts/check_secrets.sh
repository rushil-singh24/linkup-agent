#!/usr/bin/env bash
# Fails if any key from .env appears in a tracked/staged file, including inside gzip cache files.
set -u
cd "$(dirname "$0")/.."
fail=0
for k in EXA_API_KEY LINKUP_API_KEY ANTHROPIC_API_KEY; do
  v=$(grep "^$k=" .env | cut -d= -f2-)
  [ -z "$v" ] && continue
  if git grep -q --cached -F "$v"; then echo "LEAK: $k in a tracked file"; fail=1; fi
  for f in $(git diff --cached --name-only --diff-filter=AM -- '*.gz'); do
    gzip -dc "$f" | grep -qF "$v" && { echo "LEAK: $k in $f"; fail=1; }
  done
done
[ $fail -eq 0 ] && echo "secrets: clean"
exit $fail
