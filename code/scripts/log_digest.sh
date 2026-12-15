#!/usr/bin/env bash
# Commit-sized digest of a sim log: drops tt-metal info/debug lines. Usage: log_digest.sh eval/logs/sim/<name>.log
set -euo pipefail
grep -v -E '\| (info|debug|DEBUG) ' "$1" | grep -v -E '^Config\{|^\s*$' > "${1%.log}.digest.txt"
echo "exit: $(cat "$1.exit" 2>/dev/null || echo running)" >> "${1%.log}.digest.txt"
