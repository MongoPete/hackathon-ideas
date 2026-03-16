# Altair Graph Studio × MongoDB — one-command run (Siemens POC style)
#   make start   → install deps, seed if empty, start demo
#   make run     → start demo only
#   make seed    → seed (or re-seed) database

PYTHON ?= python3

.PHONY: install seed run start env

# Ensure .env exists
env:
	@if [ ! -f .env ]; then cp .env.example .env; echo "Created .env — edit with your keys, then run: make start"; fi

# Install Python dependencies
install: env
	$(PYTHON) -m pip install -q -r requirements.txt

# Seed database (full). Use "make start" for auto-seed when empty.
seed:
	$(PYTHON) seed.py

# Run demo (port 5090). Seeds automatically if DB is empty.
run: install
	$(PYTHON) seed.py --if-empty
	@echo "" && echo "  Demo:  http://localhost:5090" && echo ""
	$(PYTHON) demo.py

# One command: install, seed-if-empty, run
start: run
