#!/usr/bin/env bash
cd "$(dirname "$0")"
curl -sf localhost:5000/health >/dev/null || { setsid nohup python app.py > app.log 2>&1 < /dev/null & }
echo "App on port 5000"
