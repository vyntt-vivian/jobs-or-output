#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/scripts"
for s in [0-9]*.py; do echo "$s"; python3 -W ignore "$s"; done
