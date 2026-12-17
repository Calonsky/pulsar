"""
Pulsar - Entry point principale

Uso:
    python -m launcher.main              # avvia TUI (default)
    python -m launcher.main setup        # setup guidato
    python -m launcher.main chat         # chat da terminale
    python -m launcher.main status       # stato server
    python -m launcher.main stop         # ferma server
    python -m launcher.main models       # lista modelli
    python -m launcher.main tui          # forza TUI
"""

import sys
import os
import argparse
import logging
from pathlib import Path

# Setup logging
log_dir = Path.home() / ".pulsar"
log_dir.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(log_dir / "pulsar.log"),
    ]
)
logger = logging.getLogger(__name__)

PULSAR_DIR = Path(__file__).parent.parent


def print_banner():
    """Stampa il banner ASCII di Pulsar."""
    banner = r"""
  ██████  ██    ██ ██      ███████  █████  ██████
  ██   ██ ██    ██ ██      ██      ██   ██ ██   ██
  ██████  ██    ██ ██      ███████ ███████ ██████
  ██      ██    ██ ██           ██ ██   ██ ██   ██
  ██       ██████  ███████ ███████ ██   ██ ██   ██
"""
    try:
        from rich.console import Console
        from rich.text import Text
        c = Console()
        t = Text(banner, style="bold blue")
        c.print(t)
        c.print("  [bold]Modelli AI enormi sul tuo PC normale.[/bold]\n")
    except ImportError:
        print(banner)
        print("  Modelli AI enormi sul tuo PC normale.\n")


def cmd_setup():
    """Setup guidato: scan hardware → selezione modello → download → avvio."""
    from launcher import scanner, catalog, downloader, config, server

    print_banner()

    # 1. Scan hardware
    print("Scansione hardware in corso...\n")
    scan = scanner.scan()
    print(scanner.format_report(scan))
    print()

    # 2. Modelli compatibili
    models = catalog.get_compatible_models(scan)
    if not models:
        print("✗ Nessun modello compatibile trovato per questo hardware.")
        print("  Prova con hardware più potente o controlla models/catalog.json")
        return

    recommended = catalog.recommend_model(scan)
    print(catalog.format_model_list(models, scan))
    print()

    # 3. Selezione modello
    print(f"Modello consigliato: [{models.index(recommended) + 1}] {recommended['name']}")
    while True:
        choice = input("Quale vuoi scaricare? [invio = consigliato, numero, 'q' = esci]: ").strip()
        if choice.lower() == "q":
            return
        if choice == "":
            selected = recommended
            break
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(models):
                selected = models[idx]
                break
            print(f"  Inserisci un numero tra 1 e {len(models)}")
        except ValueError:
            print("  Inserisci un numero valido")

    print(f"\nHai scelto: {selected['name']} ({selected['size_gb']:.1f} GB)")

    # 4. Conferma download
    model_dir = Path.home() / "pulsar-models"
    confirm = input(f"Scarico in {model_dir}? [S/n]: ").strip().lower()
    if confirm == "n":
        return

    # 5. Download
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nScarico {selected['name']}...")

    try:
        model_path = downloader.download_model(
            selected,
            str(model_dir),
            progress_callback=None
        )
    except KeyboardInterrupt:
        print("\n\nDownload interrotto. Riprendi con 'pulsar setup'.")
        return
    except Exception as e:
        print(f"\n✗ Errore download: {e}")
        return

    # 6. Salva config
    cfg = config.load()
    cfg["model_path"] = model_path
    cfg["backend"] = scan.get("recommended_backend", "cpu")
    cfg["model_id"] = selected["id"]
    config.save(cfg)

    print(f"\n✓ Modello salvato in {model_path}")
    print(f"✓ Backend: {cfg['backend']}")

    # 7. Avvio
    start = input("\nAvvio il server? [S/n]: ").strip().lower()
    if start != "n":
        result = server.start_server(model_path, cfg["backend"])
        if result["success"]:
            print(f"\n✓ Server avviato (PID {result['pid']})")
            print(f"  Browser: {result['api_url'].replace('/v1', '')}")
            print(f"  API OpenAI: {result['api_url']}")
            print("\nUsa 'pulsar chat' per chattare o apri il browser.")
        else:
            print(f"\n⚠ {result['error']}")


def cmd_chat():
    """Chat da terminale via API locale."""
    from launcher import config, server

    cfg = config.load()
    port = cfg.get("port", 8000)

    status = server.get_status()
    if not status["running"]:
        print("✗ Server non in esecuzione. Avvialo con: pulsar setup")
        return

    if not status["api_responsive"]:
        print("⚠ Server in avvio, attendo...")
        if not server.wait_ready(port=port, timeout=60):
            print("✗ Server non risponde. Controlla i log in ~/.pulsar/server.log")
            return

    print_banner()
    print(f"Modello: {cfg.get('model_id', 'pulsar')} | API: {status['api_url']}")
    print("Scrivi il tuo messaggio. 'exit' per uscire, 'reset' per nuova conversazione.\n")

    messages = []
    while True:
        try:
            user_input = input("Tu: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nArrivederci!")
            break

        if not user_input:
            continue
        if user_input.lower() == "exit":
            print("Arrivederci!")
            break
        if user_input.lower() == "reset":
            messages = []
            print("✓ Conversazione resettata.\n")
            continue

        messages.append({"role": "user", "content": user_input})
        response = server.chat_completion(messages, port=port)

        if response is None:
            print("✗ Errore: nessuna risposta dal server\n")
            messages.pop()
        else:
            messages.append({"role": "assistant", "content": response})
            print(f"\nPulsar: {response}\n")


def cmd_status():
    """Mostra lo stato del server."""
    from launcher import server, config
    cfg = config.load()
    status = server.get_status()

    try:
        from rich.console import Console
        from rich.table import Table
        c = Console()
        t = Table(title="Stato Pulsar", show_header=False, box=None, padding=(0, 2))
        t.add_column(style="bold")
        t.add_column()

        t.add_row("Server", "🟢 attivo" if status["running"] else "🔴 fermo")
        t.add_row("API", "✓ risponde" if status["api_responsive"] else "✗ non risponde")
        if status["pid"]:
            t.add_row("PID", str(status["pid"]))
        t.add_row("URL API", status["api_url"])
        t.add_row("Modello", cfg.get("model_id", "—"))
        t.add_row("Backend", cfg.get("backend", "—"))

        c.print(t)
    except ImportError:
        print(f"Server: {'attivo' if status['running'] else 'fermo'}")
        print(f"API: {'risponde' if status['api_responsive'] else 'non risponde'}")
        print(f"URL: {status['api_url']}")


def cmd_stop():
    """Ferma il server."""
    from launcher import server
    result = server.stop_server()
    if result["success"]:
        print(f"✓ {result.get('message', 'Server fermato')}")
    else:
        print(f"✗ {result.get('error', 'Errore')}")


def cmd_models():
    """Lista modelli nel catalogo."""
    from launcher import catalog, scanner
    models = catalog.load_catalog()

    try:
        from rich.console import Console
        from rich.table import Table
        c = Console()
        t = Table(title="Modelli disponibili in Pulsar")
        t.add_column("ID", style="cyan")
        t.add_column("Nome")
        t.add_column("Tipo")
        t.add_column("Dim.", justify="right")
        t.add_column("RAM min", justify="right")
        t.add_column("Backend")

        for m in models:
            t.add_row(
                m["id"],
                m["name"],
                m["type"],
                f"{m['size_gb']:.1f} GB",
                f"{m['ram_min_gb']} GB",
                ", ".join(m["backends"])
            )
        c.print(t)
    except ImportError:
        for m in models:
            print(f"{m['id']:30} {m['name']:30} {m['size_gb']:.1f}GB")


def cmd_tui():
    """Avvia la TUI Textual."""
    try:
        from ui.tui.app import PulsarApp
        app = PulsarApp()
        app.run()
    except ImportError as e:
        print(f"✗ Impossibile avviare TUI: {e}")
        print("  Installa con: pip install textual")
        print("  Oppure usa: pulsar chat (terminale semplice)")


def main():
    parser = argparse.ArgumentParser(
        prog="pulsar",
        description="Pulsar - Modelli AI enormi sul tuo PC normale"
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="tui",
        choices=["setup", "chat", "status", "stop", "models", "tui"],
        help="Comando da eseguire (default: tui)"
    )
    parser.add_argument("--version", action="version", version="Pulsar 0.1.0")

    args = parser.parse_args()

    commands = {
        "setup": cmd_setup,
        "chat": cmd_chat,
        "status": cmd_status,
        "stop": cmd_stop,
        "models": cmd_models,
        "tui": cmd_tui,
    }

    try:
        commands[args.command]()
    except KeyboardInterrupt:
        print("\nInterrotto.")
    except Exception as e:
        logger.exception(f"Errore in {args.command}")
        print(f"✗ Errore: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
