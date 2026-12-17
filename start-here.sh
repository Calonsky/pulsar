#!/bin/bash
# Pulsar - Local AI Engine
# Avvio rapido per Linux e macOS

set -e

PULSAR_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON=""

# --- Colori ---
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
BOLD='\033[1m'
NC='\033[0m'

echo ""
echo -e "${BOLD}${BLUE}"
echo "  ██████  ██    ██ ██      ███████  █████  ██████  "
echo "  ██   ██ ██    ██ ██      ██      ██   ██ ██   ██ "
echo "  ██████  ██    ██ ██      ███████ ███████ ██████  "
echo "  ██      ██    ██ ██           ██ ██   ██ ██   ██ "
echo "  ██       ██████  ███████ ███████ ██   ██ ██   ██ "
echo -e "${NC}"
echo -e "${BOLD}  Modelli AI enormi sul tuo PC normale.${NC}"
echo ""

# --- Trova Python ---
for cmd in python3.12 python3.11 python3.10 python3 python; do
    if command -v "$cmd" &>/dev/null; then
        VER=$("$cmd" -c "import sys; print(sys.version_info[:2] >= (3,10))" 2>/dev/null)
        if [ "$VER" = "True" ]; then
            PYTHON="$cmd"
            break
        fi
    fi
done

if [ -z "$PYTHON" ]; then
    echo -e "${RED}✗ Python 3.10+ non trovato.${NC}"
    echo ""
    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "  Installa con Homebrew:"
        echo -e "  ${YELLOW}brew install python${NC}"
    else
        echo "  Installa con apt:"
        echo -e "  ${YELLOW}sudo apt install python3 python3-pip${NC}"
    fi
    exit 1
fi

echo -e "${GREEN}✓ Python trovato: $PYTHON${NC}"

# --- Installa dipendenze se mancano ---
echo -e "${BLUE}→ Verifico dipendenze Python...${NC}"
if ! "$PYTHON" -c "import textual, rich, psutil, requests, tqdm" &>/dev/null 2>&1; then
    echo -e "${YELLOW}  Installo dipendenze...${NC}"
    "$PYTHON" -m pip install -r "$PULSAR_DIR/requirements.txt" --quiet --user
    echo -e "${GREEN}✓ Dipendenze installate${NC}"
else
    echo -e "${GREEN}✓ Dipendenze OK${NC}"
fi

echo ""

# --- Avvia Pulsar ---
cd "$PULSAR_DIR"

# Argomenti passati allo script
if [ "$1" = "--tui" ] || [ "$1" = "" ]; then
    echo -e "${BLUE}→ Avvio interfaccia...${NC}"
    echo ""
    exec "$PYTHON" -m launcher.main "$@"
else
    exec "$PYTHON" -m launcher.main "$@"
fi
