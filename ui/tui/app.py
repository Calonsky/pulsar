"""
Pulsar - Interfaccia TUI con Textual

Schermata principale con:
- Splash screen con banner ASCII
- Hardware scan in tempo reale
- Selezione modello interattiva
- Download con progress bar
- Chat con il modello
"""

from __future__ import annotations
import os
import sys
import threading
from pathlib import Path
from typing import Optional

try:
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Container, Vertical, Horizontal, ScrollableContainer
    from textual.screen import Screen
    from textual.widgets import (
        Header, Footer, Static, Button, Label,
        Input, RichLog, ProgressBar, DataTable,
        ListView, ListItem, LoadingIndicator
    )
    from textual.reactive import reactive
    from textual import work
    from rich.text import Text
    from rich.markdown import Markdown
    TEXTUAL_OK = True
except ImportError:
    TEXTUAL_OK = False


BANNER = """
  ██████  ██    ██ ██      ███████  █████  ██████
  ██   ██ ██    ██ ██      ██      ██   ██ ██   ██
  ██████  ██    ██ ██      ███████ ███████ ██████
  ██      ██    ██ ██           ██ ██   ██ ██   ██
  ██       ██████  ███████ ███████ ██   ██ ██   ██
"""


# ─────────────────────────────────────────────────────────────
# Schermata: Splash / Welcome
# ─────────────────────────────────────────────────────────────

class SplashScreen(Screen):
    """Schermata di benvenuto."""

    BINDINGS = [
        Binding("enter", "start_scan", "Avvia"),
        Binding("q", "app.quit", "Esci"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Container(
            Static(BANNER, id="banner"),
            Static("[bold blue]Modelli AI enormi sul tuo PC normale.[/bold blue]", id="tagline"),
            Static("", id="spacer"),
            Static("[dim]Premi INVIO per iniziare  ·  Q per uscire[/dim]", id="hint"),
            id="splash-container"
        )
        yield Footer()

    def action_start_scan(self):
        self.app.push_screen(ScanScreen())

    DEFAULT_CSS = """
    SplashScreen {
        background: $surface;
        align: center middle;
    }
    #splash-container {
        align: center middle;
        height: auto;
        padding: 2 4;
    }
    #banner {
        color: $accent;
        text-align: center;
    }
    #tagline {
        text-align: center;
        margin-top: 1;
    }
    #hint {
        text-align: center;
        margin-top: 2;
    }
    """


# ─────────────────────────────────────────────────────────────
# Schermata: Scan Hardware
# ─────────────────────────────────────────────────────────────

class ScanScreen(Screen):
    """Schermata scansione hardware."""

    BINDINGS = [
        Binding("q", "app.quit", "Esci"),
        Binding("escape", "app.pop_screen", "Indietro"),
    ]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Container(
            Static("[bold]Scansione hardware[/bold]", id="scan-title"),
            RichLog(id="scan-log", highlight=True, markup=True),
            LoadingIndicator(id="scan-loading"),
            Horizontal(
                Button("Continua →", id="btn-continue", variant="primary", disabled=True),
                Button("Esci", id="btn-quit", variant="error"),
                id="scan-buttons"
            ),
            id="scan-container"
        )
        yield Footer()

    def on_mount(self):
        self.scan_result = None
        self._start_scan()

    @work(thread=True)
    def _start_scan(self):
        """Esegue la scansione in background."""
        log = self.query_one("#scan-log", RichLog)
        try:
            from launcher import scanner
            self.call_from_thread(log.write, "[yellow]→ Avvio scansione...[/yellow]")
            result = scanner.scan(progress_cb=lambda msg: self.call_from_thread(log.write, msg))
            self.scan_result = result
            self.call_from_thread(log.write, "")
            self.call_from_thread(log.write, scanner.format_report(result))
            self.call_from_thread(self._scan_done)
        except Exception as e:
            self.call_from_thread(log.write, f"[red]✗ Errore scansione: {e}[/red]")
            self.call_from_thread(self._scan_done)

    def _scan_done(self):
        self.query_one("#scan-loading").display = False
        self.query_one("#btn-continue").disabled = False

    def on_button_pressed(self, event: Button.Pressed):
        if event.button.id == "btn-continue":
            if self.scan_result:
                self.app.scan_result = self.scan_result
                self.app.push_screen(ModelSelectScreen())
        elif event.button.id == "btn-quit":
            self.app.exit()

    DEFAULT_CSS = """
    ScanScreen {
        background: $surface;
    }
    #scan-container {
        height: 100%;
        padding: 1 2;
    }
    #scan-title {
        margin-bottom: 1;
        color: $accent;
    }
    #scan-log {
        height: 1fr;
        border: round $primary;
        padding: 0 1;
    }
    #scan-loading {
        margin: 1 0;
        height: 1;
    }
    #scan-buttons {
        margin-top: 1;
        height: auto;
    }
    """


# ─────────────────────────────────────────────────────────────
# Schermata: Selezione Modello
# ─────────────────────────────────────────────────────────────

class ModelSelectScreen(Screen):
    """Schermata selezione modello."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Indietro"),
        Binding("q", "app.quit", "Esci"),
    ]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Container(
            Static("[bold]Seleziona un modello[/bold]", id="model-title"),
            DataTable(id="model-table"),
            Static("", id="model-desc"),
            Horizontal(
                Button("⬇ Scarica selezionato", id="btn-download", variant="primary"),
                Button("← Indietro", id="btn-back"),
                id="model-buttons"
            ),
            id="model-container"
        )
        yield Footer()

    def on_mount(self):
        self._populate_table()

    def _populate_table(self):
        table = self.query_one("#model-table", DataTable)
        table.add_columns("", "Nome", "Tipo", "Dimensione", "RAM min", "Velocità est.")

        try:
            from launcher import catalog
            scan = getattr(self.app, "scan_result", {})
            models = catalog.get_compatible_models(scan) if scan else catalog.load_catalog()
            self.models = models
            recommended = catalog.recommend_model(scan) if scan else (models[0] if models else None)

            for i, m in enumerate(models):
                star = "★" if m.get("id") == (recommended or {}).get("id") else " "
                backend = getattr(self.app, "scan_result", {}).get("recommended_backend", "cpu")
                tps_key = f"{backend}_{m.get('vram_good_gb', 0)}gb"
                tps = m.get("tokens_per_sec_estimate", {}).get(tps_key, "?")

                table.add_row(
                    star,
                    m["name"],
                    m["type"],
                    f"{m['size_gb']:.1f} GB",
                    f"{m['ram_min_gb']} GB",
                    f"~{tps} tok/s" if tps != "?" else "—",
                    key=str(i)
                )
        except Exception as e:
            self.query_one("#model-desc", Static).update(f"[red]Errore caricamento catalogo: {e}[/red]")

    def on_data_table_row_selected(self, event: DataTable.RowSelected):
        idx = int(event.row_key.value)
        if hasattr(self, "models") and idx < len(self.models):
            m = self.models[idx]
            self.selected_model = m
            self.query_one("#model-desc", Static).update(
                f"[bold]{m['name']}[/bold]\n{m.get('description', '')}\n"
                f"Tags: {', '.join(m.get('tags', []))}"
            )

    def on_button_pressed(self, event: Button.Pressed):
        if event.button.id == "btn-download":
            if hasattr(self, "selected_model"):
                self.app.selected_model = self.selected_model
                self.app.push_screen(DownloadScreen())
            else:
                self.query_one("#model-desc", Static).update(
                    "[yellow]Seleziona un modello dalla tabella prima.[/yellow]"
                )
        elif event.button.id == "btn-back":
            self.app.pop_screen()

    DEFAULT_CSS = """
    ModelSelectScreen {
        background: $surface;
    }
    #model-container {
        height: 100%;
        padding: 1 2;
    }
    #model-title {
        margin-bottom: 1;
        color: $accent;
    }
    #model-table {
        height: 1fr;
        border: round $primary;
    }
    #model-desc {
        height: 3;
        margin: 1 0;
        padding: 0 1;
        border: round $surface-lighten-1;
    }
    #model-buttons {
        height: auto;
    }
    """


# ─────────────────────────────────────────────────────────────
# Schermata: Download
# ─────────────────────────────────────────────────────────────

class DownloadScreen(Screen):
    """Schermata download modello."""

    BINDINGS = [
        Binding("escape", "cancel_download", "Annulla"),
    ]

    progress = reactive(0.0)
    status_msg = reactive("Preparazione download...")

    def compose(self) -> ComposeResult:
        yield Header()
        yield Container(
            Static("[bold]Download modello[/bold]", id="dl-title"),
            Static("", id="dl-model-name"),
            Static("", id="dl-status"),
            ProgressBar(id="dl-progress", total=100, show_eta=True),
            Static("", id="dl-bytes"),
            RichLog(id="dl-log", markup=True),
            Horizontal(
                Button("Avvia server →", id="btn-start-server", variant="success", disabled=True),
                Button("Annulla", id="btn-cancel", variant="error"),
                id="dl-buttons"
            ),
            id="dl-container"
        )
        yield Footer()

    def on_mount(self):
        model = getattr(self.app, "selected_model", {})
        self.query_one("#dl-model-name", Static).update(
            f"Modello: [bold]{model.get('name', '?')}[/bold] "
            f"({model.get('size_gb', 0):.1f} GB)"
        )
        self.model_path = None
        self._start_download()

    @work(thread=True)
    def _start_download(self):
        """Scarica il modello in background."""
        log = self.query_one("#dl-log", RichLog)
        model = getattr(self.app, "selected_model", {})
        model_dir = Path.home() / "pulsar-models"
        model_dir.mkdir(parents=True, exist_ok=True)

        try:
            from launcher import downloader

            def on_progress(downloaded, total, speed):
                pct = int((downloaded / total) * 100) if total else 0
                mb = downloaded / 1024 / 1024
                total_mb = total / 1024 / 1024
                speed_mb = speed / 1024 / 1024 if speed else 0
                self.call_from_thread(
                    self.query_one("#dl-bytes", Static).update,
                    f"{mb:.1f} MB / {total_mb:.1f} MB  —  {speed_mb:.1f} MB/s"
                )
                self.call_from_thread(
                    self.query_one("#dl-progress", ProgressBar).update,
                    progress=pct
                )

            self.call_from_thread(log.write, f"[yellow]→ Scarico da {model.get('url', '?')}[/yellow]")
            path = downloader.download_model(model, str(model_dir), progress_callback=on_progress)
            self.model_path = path
            self.call_from_thread(log.write, f"[green]✓ Download completato: {path}[/green]")
            self.call_from_thread(self._download_done)

        except Exception as e:
            self.call_from_thread(log.write, f"[red]✗ Errore: {e}[/red]")

    def _download_done(self):
        self.query_one("#btn-start-server").disabled = False
        self.query_one("#btn-cancel").label = "← Indietro"

        from launcher import config
        scan = getattr(self.app, "scan_result", {})
        cfg = config.load()
        cfg["model_path"] = self.model_path
        cfg["backend"] = scan.get("recommended_backend", "cpu")
        cfg["model_id"] = getattr(self.app, "selected_model", {}).get("id", "pulsar")
        config.save(cfg)

    def on_button_pressed(self, event: Button.Pressed):
        if event.button.id == "btn-start-server":
            if self.model_path:
                self.app.model_path = self.model_path
                self.app.push_screen(ChatScreen())
        elif event.button.id == "btn-cancel":
            self.app.pop_screen()

    def action_cancel_download(self):
        self.app.pop_screen()

    DEFAULT_CSS = """
    DownloadScreen {
        background: $surface;
    }
    #dl-container {
        height: 100%;
        padding: 1 2;
    }
    #dl-title { margin-bottom: 1; color: $accent; }
    #dl-model-name { margin-bottom: 1; }
    #dl-progress { margin: 1 0; }
    #dl-bytes { margin-bottom: 1; color: $text-muted; }
    #dl-log { height: 1fr; border: round $surface-lighten-1; padding: 0 1; }
    #dl-buttons { height: auto; margin-top: 1; }
    """


# ─────────────────────────────────────────────────────────────
# Schermata: Chat
# ─────────────────────────────────────────────────────────────

class ChatScreen(Screen):
    """Schermata chat principale."""

    BINDINGS = [
        Binding("ctrl+r", "reset_chat", "Reset chat"),
        Binding("escape", "app.pop_screen", "Menu"),
        Binding("ctrl+q", "app.quit", "Esci"),
    ]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Container(
            RichLog(id="chat-log", highlight=True, markup=True, wrap=True),
            Horizontal(
                Input(placeholder="Scrivi un messaggio... (Invio per inviare)", id="chat-input"),
                Button("➤", id="btn-send", variant="primary"),
                id="chat-input-row"
            ),
            id="chat-container"
        )
        yield Footer()

    def on_mount(self):
        self.messages = []
        self.waiting = False
        log = self.query_one("#chat-log", RichLog)
        log.write("[bold blue]⚡ Pulsar[/bold blue] — Chat locale")

        from launcher import server, config
        cfg = config.load()
        status = server.get_status()
        if status["running"] and status["api_responsive"]:
            log.write(f"[green]✓ Server attivo · {cfg.get('model_id', 'pulsar')} · {status['api_url']}[/green]\n")
        else:
            log.write("[yellow]⚠ Server non attivo. Avvialo prima con il setup.[/yellow]\n")

        # Focus sull'input
        self.query_one("#chat-input").focus()

    def on_button_pressed(self, event: Button.Pressed):
        if event.button.id == "btn-send":
            self._send_message()

    def on_input_submitted(self, event: Input.Submitted):
        if event.input.id == "chat-input":
            self._send_message()

    def _send_message(self):
        if self.waiting:
            return
        input_widget = self.query_one("#chat-input", Input)
        text = input_widget.value.strip()
        if not text:
            return

        input_widget.value = ""
        log = self.query_one("#chat-log", RichLog)
        log.write(f"\n[bold green]Tu:[/bold green] {text}")
        self.messages.append({"role": "user", "content": text})
        self.waiting = True
        self._get_response(text)

    @work(thread=True)
    def _get_response(self, text: str):
        log = self.query_one("#chat-log", RichLog)
        self.call_from_thread(log.write, "[dim]Pulsar sta scrivendo...[/dim]")

        from launcher import server, config
        cfg = config.load()
        response = server.chat_completion(
            self.messages,
            model=cfg.get("model_id", "pulsar"),
            port=cfg.get("port", 8000)
        )

        if response:
            self.messages.append({"role": "assistant", "content": response})
            self.call_from_thread(log.write, f"\n[bold blue]Pulsar:[/bold blue] {response}\n")
        else:
            self.call_from_thread(log.write, "[red]✗ Nessuna risposta dal server.[/red]\n")
            self.messages.pop()

        self.waiting = False

    def action_reset_chat(self):
        self.messages = []
        log = self.query_one("#chat-log", RichLog)
        log.clear()
        log.write("[dim]Conversazione resettata.[/dim]\n")

    DEFAULT_CSS = """
    ChatScreen {
        background: $surface;
    }
    #chat-container {
        height: 100%;
        padding: 1 2;
    }
    #chat-log {
        height: 1fr;
        border: round $primary;
        padding: 0 1;
    }
    #chat-input-row {
        height: auto;
        margin-top: 1;
    }
    #chat-input {
        width: 1fr;
    }
    #btn-send {
        width: auto;
        margin-left: 1;
    }
    """


# ─────────────────────────────────────────────────────────────
# App principale
# ─────────────────────────────────────────────────────────────

class PulsarApp(App):
    """App TUI principale di Pulsar."""

    CSS = """
    App {
        background: $surface;
    }
    Header {
        background: $accent;
        color: $text;
    }
    Footer {
        background: $surface-darken-1;
    }
    Button {
        margin: 0 1;
    }
    """

    TITLE = "Pulsar ⚡"
    SUB_TITLE = "Modelli AI locali"

    BINDINGS = [
        Binding("ctrl+q", "quit", "Esci", show=True),
    ]

    def on_mount(self):
        self.scan_result = None
        self.selected_model = None
        self.model_path = None
        self.push_screen(SplashScreen())


def main():
    if not TEXTUAL_OK:
        print("✗ Textual non installato.")
        print("  Installa con: pip install textual")
        sys.exit(1)
    app = PulsarApp()
    app.run()


if __name__ == "__main__":
    main()
