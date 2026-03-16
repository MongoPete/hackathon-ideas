#!/usr/bin/env bash
# One-command startup:
#   - Create .env from example if missing
#   - Install deps
#   - Seed DB only if empty (first run)
#   - Start demo at http://localhost:5090
#
# Usage: ./start.sh

set -e
cd "$(dirname "$0")"

# 1. Ensure .env exists
if [ ! -f .env ]; then
  cp .env.example .env
  echo ""
  echo "  Created .env. Add your keys (MONGODB_URI, VOYAGE_API_KEY), then run: ./start.sh"
  echo ""
  exit 0
fi

# 2. Install deps (use python -m pip so it works when pip isn't on PATH)
python3 -m pip install -q -r requirements.txt

# 3. Seed only if DB is empty (first run)
python3 seed.py --if-empty

# 4. Free port 5090 if in use (e.g. previous run)
if lsof -ti:5090 >/dev/null 2>&1; then
  echo "  Stopping process on port 5090..."
  kill $(lsof -ti:5090) 2>/dev/null || true
  sleep 1
fi

# 5. Run demo
echo ""
echo "  Demo:  http://localhost:5090"
echo ""
python3 demo.py
