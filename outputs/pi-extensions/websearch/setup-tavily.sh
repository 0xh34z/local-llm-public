#!/usr/bin/env bash
set -euo pipefail

agent_dir="${HOME}/.pi/agent"
dest="${agent_dir}/websearch.json"
mkdir -p "${agent_dir}"

read -r -s -p "Tavily API key (hidden; saved locally in your Pi profile): " plain_key
echo
plain_key="${plain_key#"${plain_key%%[![:space:]]*}"}"
plain_key="${plain_key%"${plain_key##*[![:space:]]}"}"

if [[ ! "${plain_key}" =~ ^tvly-[^[:space:]]+$ ]]; then
    echo "Expected a Tavily key starting with tvly-. No file written." >&2
    exit 1
fi

umask 077
TAVILY_KEY_INPUT="${plain_key}" python3 - "${dest}" <<'PY'
import json, os, sys
from pathlib import Path
dest = Path(sys.argv[1])
dest.write_text(json.dumps({"tavilyApiKey": os.environ["TAVILY_KEY_INPUT"]}, indent=2) + "\n", encoding="utf-8")
PY
chmod 600 "${dest}"
unset plain_key
echo "Key saved in ${dest} (mode 600, outside Git). Use /reload in Pi, then /websearch-status."
