#!/usr/bin/env bash
set -euo pipefail

echo "Source files:"
find src -type f | sort

echo
echo "File type audit:"
find src -type f -exec file {} \;

echo
echo "Unexpected ELF/binary files under src:"
if find src -type f -exec file {} \; | grep -E 'ELF|executable|shared object'; then
  echo "Unexpected binary files found under src. Remove them before publishing." >&2
  exit 1
fi

echo "OK: source tree is text-only."
