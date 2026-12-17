"""Pulsar - terminal user interface (Textual >= 0.47).

Screens:
    * SplashScreen  - ASCII banner, engine status and main menu
    * ScanScreen    - hardware scan; the DataTable fills in real time
    * ModelsScreen  - interactive model list with tok/s estimates
    * DownloadScreen- download with progress bar, resume and cancel
    * ChatScreen    - streaming chat, Markdown rendering, model/tok/s header

Global keys: F1 home, F2 scan, F3 models, F4 chat, Esc back, Ctrl+Q quit.

All engine communication goes through the OpenAI-compatible API exposed by
the engine (see :mod:`launcher.server`). Every failure (engine not compiled,
server down, network errors) is reported in the UI instead of crashing.

Run with ``python -m ui.tui.app`` or ``python -m launcher.main tui``.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    from rich.markdown import Markdown as RichMarkdown
    from rich.text import Text
    from textual import work
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Center, Horizontal, Vertical, VerticalScroll
    from textual.screen import Screen
    from textual.widgets import (
        Button, DataTable, Footer, Header, Input, Label, ProgressBar, RichLog, Static,
    )
    from textual.worker import get_current_worker

    TEXTUAL_OK = True
    _IMPORT_ERROR: Optional[Exception] = None
except ImportError as _exc:  # pragma: no cover - handled in main()
    TEXTUAL_OK = False
    _IMPORT_ERROR = _exc

from launcher import catalog, config, downloader, scanner, server

log = config.get_logger("tui")

BANNER = r"""
 ██████╗ ██╗   ██╗██╗     ███████╗ █████╗ ██████╗
 ██╔══██╗██║   ██║██║     ██╔════╝██╔══██╗██╔══██╗
 ██████╔╝██║   ██║██║     ███████╗███████║██████╔╝
 ██╔═══╝ ██║   ██║██║     ╚════██║██╔══██║██╔══██╗
 ██║     ╚██████╔╝███████╗███████║██║  ██║██║  ██║
 ╚═╝      ╚═════╝ ╚══════╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝
"""
TAGLINE = "Modelli AI enormi sul tuo PC normale"


def _fmt_bytes(n: Optional[float]) -> str:
    if not n:
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


if TEXTUAL_OK:

    # ------------------------------------------------------------------
    # Splash / menu
    # ------------------------------------------------------------------

    class SplashScreen(Screen):
        """Welcome screen with banner, engine status and main menu."""

        BINDINGS = [
            Binding("s", "app.goto('scan')", "Scansione"),
            Binding("m", "app.goto('models')", "Modelli"),
            Binding("c", "app.goto('chat')", "Chat"),
            Binding("q", "app.quit", "Esci"),
        ]

        def compose(self) -> ComposeResult:
            yield Header(show_clock=True)
            with Vertical(id="splash"):
                yield Static(Text(BANNER, style="bold #7aa2ff"), id="banner")
                yield Static(Text(TAGLINE, style="italic"), id="tagline")
                yield Static("", id="splash-status")
                with Center():
                    with Horizontal(id="menu"):
                        yield Button("Scansione hardware [S]", id="go-scan", variant="primary")
                        yield Button("Modelli [M]", id="go-models")
                        yield Button("Chat [C]", id="go-chat", variant="success")
                        yield Button("Esci [Q]", id="go-quit", variant="error")
            yield Footer()

        def on_mount(self) -> None:
            self.query_one("#go-scan", Button).focus()
            self.refresh_status()

        def on_screen_resume(self) -> None:
            self.refresh_status()

        @work(thread=True, exclusive=True, group="splash-status")
        def refresh_status(self) -> None:
            """Check engine and config in background."""
            try:
                cfg = config.load()
                st = server.get_status(cfg, timeout=1.5)
                engine = st.get("engine")
                lines = [
                    f"Modello: [b]{cfg.get('model_id') or 'nessuno'}[/b]   Backend: [b]{cfg.get('backend')}[/b]",
                    "Motore: " + ("[green]pronto[/green]" if st["ready"] else
                                  "[yellow]in avvio[/yellow]" if st["running"] else
                                  ("[dim]fermo[/dim]" if engine else "[red]non compilato[/red]")),
                ]
                text = "\n".join(lines)
            except Exception as exc:  # noqa: BLE001
                log.exception("status check failed")
                text = f"[red]Errore stato: {exc}[/red]"
            self.app.call_from_thread(self.query_one("#splash-status", Static).update, text)

        def on_button_pressed(self, event: Button.Pressed) -> None:
            target = {"go-scan": "scan", "go-models": "models", "go-chat": "chat"}.get(event.button.id or "")
            if target:
                self.app.goto(target)
            elif event.button.id == "go-quit":
                self.app.exit()

    # ------------------------------------------------------------------
    # Hardware scan
    # ------------------------------------------------------------------

    class ScanScreen(Screen):
        """Hardware scan with a table populated in real time."""

        BINDINGS = [
            Binding("escape", "app.pop_screen", "Indietro"),
            Binding("r", "rescan", "Ripeti"),
            Binding("enter", "continue", "Scegli modello", show=False),
        ]

        def compose(self) -> ComposeResult:
            yield Header(show_clock=True)
            with Vertical(id="scan-body"):
                yield Label("[b]Scansione hardware[/b]", classes="title")
                yield ProgressBar(id="scan-progress", total=6, show_eta=False)
                yield DataTable(id="scan-table", zebra_stripes=True, cursor_type="none")
                yield RichLog(id="scan-log", markup=True, wrap=True, max_lines=200)
                with Horizontal(classes="buttons"):
                    yield Button("Scegli modello", id="scan-continue", variant="primary", disabled=True)
                    yield Button("Ripeti scansione", id="scan-again", disabled=True)
                    yield Button("Indietro", id="scan-back")
            yield Footer()

        def on_mount(self) -> None:
            table = self.query_one("#scan-table", DataTable)
            table.add_column("Componente", key="comp", width=12)
            table.add_column("Dettagli", key="detail")
            table.add_column("Stato", key="state", width=26)
            self.action_rescan()

        # -- table helpers ------------------------------------------------
        def _set_row(self, key: str, comp: str, detail: str, state: str = "") -> None:
            table = self.query_one("#scan-table", DataTable)
            try:
                table.get_row_index(key)
                table.update_cell(key, "detail", detail)
                table.update_cell(key, "state", state)
            except Exception:  # noqa: BLE001 - row missing
                table.add_row(comp, detail, state, key=key)

        def _on_progress(self, step: int, total: int, message: str, partial: dict) -> None:
            """Called on the UI thread for each scan step."""
            self.query_one("#scan-progress", ProgressBar).update(total=total, progress=step)
            self.query_one("#scan-log", RichLog).write(f"[cyan]>[/cyan] {message}")
            if "os" in partial:
                o = partial["os"]
                self._set_row("os", "Sistema", f"{o.get('system')} {o.get('release')} ({o.get('machine')})", "ok")
            if "cpu" in partial:
                c = partial["cpu"]
                self._set_row("cpu", "CPU", f"{c.get('name')} - {c.get('cores_physical')}C/{c.get('cores_logical')}T",
                              f"SIMD {c.get('best_simd')}")
            if "ram" in partial:
                r = partial["ram"]
                bw = r.get("bandwidth_gb_s")
                self._set_row("ram", "RAM", f"{r.get('total_gb')} GB totali, {r.get('available_gb')} GB liberi",
                              f"~{bw} GB/s" if bw else "")
            if "gpus" in partial:
                devs = partial["gpus"].get("devices", [])
                if not devs:
                    self._set_row("gpu0", "GPU", "nessuna GPU rilevata", "-")
                for i, g in enumerate(devs):
                    vram = f"{g['vram_gb']} GB" if g.get("vram_gb") else "VRAM ?"
                    self._set_row(f"gpu{i}", "iGPU" if g.get("integrated") else "GPU",
                                  f"{g.get('name')} ({vram})", ", ".join(g.get("apis") or []) or "nessuna API")
            if "disk" in partial:
                d = partial["disk"]
                speed = f"{d.get('write_mb_s')} MB/s" if d.get("write_mb_s") else "n/d"
                self._set_row("disk", "Disco", f"{d.get('type') or '?'} - {d.get('free_gb')} GB liberi", speed)
            if "backend" in partial:
                self._set_row("backend", "Backend", partial.get("backend_reason", ""),
                              f"[b]{str(partial['backend']).upper()}[/b]")
            if "estimate" in partial:
                e = partial["estimate"]
                self._set_row("est", "Stima", e.get("reference_model", ""), f"~{e.get('tokens_per_sec')} tok/s")

        # -- worker ------------------------------------------------------
        @work(thread=True, exclusive=True, group="scan")
        def run_scan(self) -> None:
            """Run the scan in a worker thread."""
            def cb(step: int, total: int, msg: str, partial: dict) -> None:
                if get_current_worker().is_cancelled:
                    return
                snapshot = dict(partial)
                self.app.call_from_thread(self._on_progress, step, total, msg, snapshot)

            try:
                result = scanner.scan(progress=cb)
            except Exception as exc:  # noqa: BLE001
                log.exception("scan failed")
                self.app.call_from_thread(self._scan_failed, str(exc))
                return
            self.app.call_from_thread(self._scan_done, result)

        def _scan_done(self, result: dict[str, Any]) -> None:
            self.app.scan_result = result
            try:
                cfg = config.load()
                cfg["backend"] = result["backend"]
                config.save(cfg)
            except Exception:  # noqa: BLE001
                log.exception("cannot save backend")
            out = self.query_one("#scan-log", RichLog)
            for w in result.get("warnings", []):
                out.write(f"[yellow]! {w}[/yellow]")
            out.write(f"[green]Scansione completata in {result.get('scan_time_s')} s[/green]")
            self.query_one("#scan-continue", Button).disabled = False
            self.query_one("#scan-again", Button).disabled = False
            self.query_one("#scan-continue", Button).focus()
            self.app.notify(f"Backend consigliato: {result['backend'].upper()}", title="Scansione")

        def _scan_failed(self, err: str) -> None:
            self.query_one("#scan-log", RichLog).write(f"[red]Errore scansione: {err}[/red]")
            self.query_one("#scan-again", Button).disabled = False

        # -- actions -----------------------------------------------------
        def action_rescan(self) -> None:
            self.query_one("#scan-table", DataTable).clear()
            self.query_one("#scan-log", RichLog).clear()
            self.query_one("#scan-progress", ProgressBar).update(progress=0)
            self.query_one("#scan-continue", Button).disabled = True
            self.query_one("#scan-again", Button).disabled = True
            self.run_scan()

        def action_continue(self) -> None:
            if self.app.scan_result:
                self.app.push_screen(ModelsScreen())

        def on_button_pressed(self, event: Button.Pressed) -> None:
            if event.button.id == "scan-continue":
                self.action_continue()
            elif event.button.id == "scan-again":
                self.action_rescan()
            elif event.button.id == "scan-back":
                self.app.pop_screen()

    # ------------------------------------------------------------------
    # Model selection
    # ------------------------------------------------------------------

    class ModelsScreen(Screen):
        """Interactive model list with compatibility and tok/s estimates."""

        BINDINGS = [
            Binding("escape", "app.pop_screen", "Indietro"),
            Binding("a", "toggle_all", "Mostra tutti"),
            Binding("d", "download", "Scarica / usa"),
        ]

        def __init__(self) -> None:
            super().__init__()
            self.show_all = False
            self.models: list[dict[str, Any]] = []
            self.recommended_id: Optional[str] = None

        def compose(self) -> ComposeResult:
            yield Header(show_clock=True)
            with Vertical(id="models-body"):
                yield Label("[b]Modelli[/b]  (Invio = scarica/usa, A = mostra tutti)", classes="title")
                yield Static("", id="models-info")
                yield DataTable(id="models-table", zebra_stripes=True, cursor_type="row")
                yield Static("", id="model-desc")
                with Horizontal(classes="buttons"):
                    yield Button("Scarica / usa", id="models-download", variant="primary")
                    yield Button("Mostra tutti", id="models-all")
                    yield Button("Indietro", id="models-back")
            yield Footer()

        def on_mount(self) -> None:
            table = self.query_one("#models-table", DataTable)
            for label, key in (("", "rec"), ("Nome", "name"), ("Tipo", "type"), ("Dim.", "size"),
                               ("RAM min", "ram"), ("tok/s", "tps"), ("Stato", "state")):
                table.add_column(label, key=key)
            if self.app.scan_result is None:
                self.query_one("#models-info", Static).update("Scansione rapida dell'hardware in corso...")
                self.quick_scan()
            else:
                self.populate()

        @work(thread=True, exclusive=True, group="models-scan")
        def quick_scan(self) -> None:
            """Scan without the disk benchmark so estimates are available."""
            try:
                result = scanner.scan(progress=None, disk_test=False)
            except Exception as exc:  # noqa: BLE001
                log.exception("quick scan failed")
                self.app.call_from_thread(self.app.notify, f"Scansione fallita: {exc}", severity="error")
                result = None
            def done() -> None:
                self.app.scan_result = result
                self.populate()
            self.app.call_from_thread(done)

        def populate(self) -> None:
            """Fill the table from the catalog."""
            table = self.query_one("#models-table", DataTable)
            table.clear()
            info = self.query_one("#models-info", Static)
            err = catalog.catalog_error()
            if err:
                info.update(f"[red]{err}[/red]")
                return
            scan = self.app.scan_result or {}
            all_models = catalog.load_catalog()
            try:
                if scan:
                    compatible = catalog.get_compatible_models(scan, all_models)
                    rec = catalog.recommend_model(scan, all_models)
                    self.recommended_id = rec["id"] if rec else None
                    if self.show_all:
                        ids = {m["id"] for m in compatible}
                        extra = []
                        for m in all_models:
                            if m["id"] not in ids:
                                mm = dict(m)
                                mm["_compat"] = catalog.check_compatibility(m, scan)
                                mm["_tps"] = catalog.estimate_tps(m, scan)
                                extra.append(mm)
                        self.models = compatible + extra
                    else:
                        self.models = compatible
                else:
                    self.models = list(all_models)
            except Exception as exc:  # noqa: BLE001
                log.exception("populate failed")
                info.update(f"[red]Errore catalogo: {exc}[/red]")
                return

            downloaded = config.load_models()
            for i, m in enumerate(self.models):
                compat = m.get("_compat") or {}
                if m["id"] in downloaded:
                    state = "[green]scaricato[/green]"
                elif compat.get("level") == "no":
                    state = "[red]non compatibile[/red]"
                elif compat.get("level") == "ok":
                    state = "[yellow]al limite[/yellow]"
                else:
                    state = "compatibile"
                tps = m.get("_tps")
                table.add_row(
                    "*" if m["id"] == self.recommended_id else "",
                    m.get("name", m["id"]), m.get("type", ""),
                    f"{float(m.get('size_gb') or 0):.1f} GB", f"{m.get('ram_min_gb', '?')} GB",
                    f"~{tps:g}" if tps else "?", state, key=str(i),
                )
            backend = (scan.get("backend") or "?").upper()
            info.update(f"Backend: [b]{backend}[/b]   Modelli: {len(self.models)}   "
                        f"[dim]* = consigliato[/dim]")
            if not self.models:
                self.query_one("#model-desc", Static).update(
                    "[yellow]Nessun modello compatibile. Premi A per vederli tutti.[/yellow]")
                return
            if self.recommended_id:
                for i, m in enumerate(self.models):
                    if m["id"] == self.recommended_id:
                        table.move_cursor(row=i)
                        break
            table.focus()
            self._describe(table.cursor_row)

        def _selected(self) -> Optional[dict[str, Any]]:
            table = self.query_one("#models-table", DataTable)
            idx = table.cursor_row
            if 0 <= idx < len(self.models):
                return self.models[idx]
            return None

        def _describe(self, idx: int) -> None:
            if not (0 <= idx < len(self.models)):
                return
            m = self.models[idx]
            reasons = (m.get("_compat") or {}).get("reasons") or []
            text = (f"[b]{m.get('name')}[/b] - {m.get('quantization', '')}  "
                    f"backend: {', '.join(m.get('backends', []))}\n{m.get('description', '')}\n"
                    f"[dim]tag: {', '.join(m.get('tags', []))}[/dim]")
            if reasons:
                text += "\n[yellow]" + "; ".join(reasons) + "[/yellow]"
            self.query_one("#model-desc", Static).update(text)

        def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
            self._describe(event.cursor_row)

        def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
            self.action_download()

        def action_toggle_all(self) -> None:
            self.show_all = not self.show_all
            self.query_one("#models-all", Button).label = "Solo compatibili" if self.show_all else "Mostra tutti"
            self.populate()

        def action_download(self) -> None:
            m = self._selected()
            if m is None:
                self.app.notify("Seleziona un modello", severity="warning")
                return
            if (m.get("_compat") or {}).get("level") == "no":
                self.app.notify("Modello non compatibile con questo PC", severity="error")
                return
            downloaded = config.load_models()
            if m["id"] in downloaded:
                path = downloaded[m["id"]]["path"]
                cfg = config.load()
                cfg.update(model_id=m["id"], model_path=path)
                if self.app.scan_result:
                    cfg["backend"] = self.app.scan_result.get("backend", cfg.get("backend"))
                config.save(cfg)
                self.app.notify(f"Modello selezionato: {m['name']}")
                self.app.goto("chat")
                return
            self.app.selected_model = m
            self.app.push_screen(DownloadScreen(m))

        def on_button_pressed(self, event: Button.Pressed) -> None:
            if event.button.id == "models-download":
                self.action_download()
            elif event.button.id == "models-all":
                self.action_toggle_all()
            elif event.button.id == "models-back":
                self.app.pop_screen()

    # ------------------------------------------------------------------
    # Download
    # ------------------------------------------------------------------

    class DownloadScreen(Screen):
        """Download a model with a progress bar (resumable, cancellable)."""

        BINDINGS = [Binding("escape", "cancel", "Annulla / indietro")]

        def __init__(self, model: dict[str, Any]) -> None:
            super().__init__()
            self.model = model
            self.cancel_event = threading.Event()
            self.model_path: Optional[str] = None
            self.running = False

        def compose(self) -> ComposeResult:
            yield Header(show_clock=True)
            with Vertical(id="dl-body"):
                yield Label(f"[b]Download:[/b] {self.model.get('name')} "
                            f"({float(self.model.get('size_gb') or 0):.1f} GB)", classes="title")
                yield Static("", id="dl-target")
                yield ProgressBar(id="dl-progress", total=None, show_eta=True)
                yield Static("In attesa...", id="dl-stats")
                yield RichLog(id="dl-log", markup=True, wrap=True)
                with Horizontal(classes="buttons"):
                    yield Button("Avvia chat", id="dl-chat", variant="success", disabled=True)
                    yield Button("Annulla", id="dl-cancel", variant="error")
            yield Footer()

        def on_mount(self) -> None:
            cfg = config.load()
            self.target_dir = Path(cfg.get("model_dir") or config.get_default()["model_dir"]).expanduser()
            self.query_one("#dl-target", Static).update(f"Destinazione: {self.target_dir}")
            part = downloader.partial_size(self.model, self.target_dir)
            if part:
                self.query_one("#dl-log", RichLog).write(f"Ripresa download da {_fmt_bytes(part)}")
            self.start_download()

        @work(thread=True, exclusive=True, group="download")
        def start_download(self) -> None:
            """Download in a worker thread."""
            self.running = True
            last = [0.0]

            def cb(done: int, total: Optional[int], speed: float) -> bool:
                if self.cancel_event.is_set():
                    return False
                now = time.monotonic()
                if now - last[0] >= 0.25 or (total and done >= total):
                    last[0] = now
                    self.app.call_from_thread(self._progress, done, total, speed)
                return True

            try:
                url = downloader.resolve_url(self.model)
                self.app.call_from_thread(self.query_one("#dl-log", RichLog).write, f"Sorgente: {url}")
                path = downloader.download_model(self.model, self.target_dir,
                                                 progress_callback=cb, show_progress=False)
            except downloader.DownloadCancelled:
                self.app.call_from_thread(self._finished, None, "Download annullato (riprendibile).")
                return
            except Exception as exc:  # noqa: BLE001
                log.exception("download failed")
                self.app.call_from_thread(self._finished, None, f"Errore: {exc}")
                return
            self.app.call_from_thread(self._finished, str(path), None)

        def _progress(self, done: int, total: Optional[int], speed: float) -> None:
            bar = self.query_one("#dl-progress", ProgressBar)
            if total:
                bar.update(total=total, progress=done)
            eta = ""
            if total and speed > 0:
                secs = int((total - done) / speed)
                eta = f"  ETA {secs // 3600:d}:{secs % 3600 // 60:02d}:{secs % 60:02d}"
            self.query_one("#dl-stats", Static).update(
                f"{_fmt_bytes(done)} / {_fmt_bytes(total)}  -  {_fmt_bytes(speed)}/s{eta}")

        def _finished(self, path: Optional[str], error: Optional[str]) -> None:
            self.running = False
            out = self.query_one("#dl-log", RichLog)
            cancel_btn = self.query_one("#dl-cancel", Button)
            cancel_btn.label = "Indietro"
            if error:
                out.write(f"[red]{error}[/red]")
                self.app.notify(error, severity="error" if "Errore" in error else "warning")
                return
            self.model_path = path
            out.write(f"[green]Download completato: {path}[/green]")
            try:
                cfg = config.load()
                cfg.update(model_id=self.model["id"], model_path=path, model_dir=str(self.target_dir))
                if self.app.scan_result:
                    cfg["backend"] = self.app.scan_result.get("backend", cfg.get("backend"))
                config.save(cfg)
            except Exception as exc:  # noqa: BLE001
                out.write(f"[red]Impossibile salvare la configurazione: {exc}[/red]")
            chat_btn = self.query_one("#dl-chat", Button)
            chat_btn.disabled = False
            chat_btn.focus()

        def action_cancel(self) -> None:
            if self.running:
                self.cancel_event.set()
                self.query_one("#dl-log", RichLog).write("Annullamento...")
            else:
                self.app.pop_screen()

        def on_button_pressed(self, event: Button.Pressed) -> None:
            if event.button.id == "dl-chat":
                self.app.goto("chat")
            elif event.button.id == "dl-cancel":
                self.action_cancel()

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    class ChatMessage(Static):
        """A single chat message rendered as Markdown."""

        def __init__(self, role: str, content: str = "") -> None:
            super().__init__(classes=f"msg {role}")
            self.role = role
            self.msg_text = content

        def on_mount(self) -> None:
            self.border_title = {"user": "Tu", "assistant": "Pulsar", "system": "Sistema"}.get(self.role, self.role)
            self.set_content(self.msg_text)

        def set_content(self, content: str) -> None:
            """Replace the message text (re-rendered as Markdown)."""
            self.msg_text = content
            if self.role == "system":
                self.update(Text(content or "", style="italic"))
            else:
                self.update(RichMarkdown(content or "..."))

    class ChatScreen(Screen):
        """Streaming chat with the local engine."""

        BINDINGS = [
            Binding("escape", "app.pop_screen", "Menu"),
            Binding("ctrl+n", "new_chat", "Nuova chat"),
            Binding("ctrl+s", "stop_generation", "Stop"),
        ]

        def __init__(self) -> None:
            super().__init__()
            self.messages: list[dict[str, str]] = []
            self.busy = False
            self.stop_event = threading.Event()
            self.cfg: dict[str, Any] = {}

        def compose(self) -> ComposeResult:
            yield Header(show_clock=True)
            yield Static("", id="chat-info")
            yield VerticalScroll(id="chat-scroll")
            with Horizontal(id="chat-input-row"):
                yield Input(placeholder="Scrivi un messaggio e premi Invio...", id="chat-input")
                yield Button("Invia", id="chat-send", variant="primary")
            yield Footer()

        def on_mount(self) -> None:
            self.cfg = config.load()
            self._set_info(tps=None)
            self.sub_title = f"{self.cfg.get('model_id') or 'nessun modello'}"
            self.query_one("#chat-input", Input).focus()
            self.ensure_server()

        def _set_info(self, tps: Optional[float], state: Optional[str] = None) -> None:
            model = self.cfg.get("model_id") or "nessun modello"
            backend = str(self.cfg.get("backend") or "?").upper()
            parts = [f"[b]{model}[/b]", f"backend {backend}", server.base_url(self.cfg)]
            if tps is not None:
                parts.append(f"[green]{tps:.1f} tok/s[/green]")
                self.sub_title = f"{model} - {tps:.1f} tok/s"
            if state:
                parts.append(state)
            self.query_one("#chat-info", Static).update("  |  ".join(parts))

        def _add(self, role: str, content: str) -> ChatMessage:
            msg = ChatMessage(role, content)
            scroll = self.query_one("#chat-scroll", VerticalScroll)
            scroll.mount(msg)
            scroll.scroll_end(animate=False)
            return msg

        @work(thread=True, exclusive=True, group="server")
        def ensure_server(self) -> None:
            """Make sure the engine is up; start it if possible."""
            post = self.app.call_from_thread
            try:
                st = server.get_status(self.cfg)
                if st["ready"]:
                    post(self._set_info, None, "[green]pronto[/green]")
                    return
                if not self.cfg.get("model_path"):
                    post(self._add, "system", "Nessun modello configurato. Vai su Modelli (F3) per sceglierne uno.")
                    post(self._set_info, None, "[red]nessun modello[/red]")
                    return
                if not st["running"]:
                    post(self._set_info, None, "[yellow]avvio motore...[/yellow]")
                    res = server.start_server(self.cfg)
                    if not res.get("success"):
                        post(self._add, "system", res.get("error", "Impossibile avviare il motore"))
                        post(self._set_info, None, "[red]motore non disponibile[/red]")
                        return
                    post(self._add, "system", f"Motore avviato (pid {res.get('pid')}), caricamento modello...")

                def prog(elapsed: float, _st: dict) -> None:
                    post(self._set_info, None, f"[yellow]caricamento {int(elapsed)}s[/yellow]")

                if server.wait_ready(timeout=300, config=self.cfg, poll=1.0, progress=prog):
                    post(self._set_info, None, "[green]pronto[/green]")
                    post(self._add, "system", "Motore pronto. Buona chat!")
                else:
                    tail = server.tail_log(8)
                    post(self._add, "system", "Il motore non risponde.\n" + tail)
                    post(self._set_info, None, "[red]non risponde[/red]")
            except Exception as exc:  # noqa: BLE001
                log.exception("ensure_server failed")
                post(self._add, "system", f"Errore motore: {exc}")

        def on_input_submitted(self, event: Input.Submitted) -> None:
            self.send(event.value)

        def on_button_pressed(self, event: Button.Pressed) -> None:
            if event.button.id == "chat-send":
                self.send(self.query_one("#chat-input", Input).value)

        def send(self, text: str) -> None:
            """Send a user message."""
            text = (text or "").strip()
            if not text:
                return
            if self.busy:
                self.app.notify("Attendi la fine della risposta (Ctrl+S per fermarla)", severity="warning")
                return
            self.query_one("#chat-input", Input).value = ""
            self._add("user", text)
            self.messages.append({"role": "user", "content": text})
            reply = self._add("assistant", "")
            self.busy = True
            self.stop_event.clear()
            self.generate(reply)

        @work(thread=True, exclusive=True, group="chat")
        def generate(self, reply: ChatMessage) -> None:
            """Stream the assistant reply from the API."""
            post = self.app.call_from_thread
            chunks: list[str] = []
            n = 0
            t_first: Optional[float] = None
            last_ui = 0.0
            error: Optional[str] = None
            try:
                for delta in server.chat_stream(self.messages, self.cfg):
                    if self.stop_event.is_set() or get_current_worker().is_cancelled:
                        break
                    if t_first is None:
                        t_first = time.monotonic()
                    chunks.append(delta)
                    n += 1
                    now = time.monotonic()
                    if now - last_ui > 0.08:
                        last_ui = now
                        tps = (n - 1) / (now - t_first) if n > 1 and now > t_first else None
                        post(self._stream_update, reply, "".join(chunks), tps)
            except server.ServerError as exc:
                error = str(exc)
            except Exception as exc:  # noqa: BLE001
                log.exception("chat failed")
                error = f"Errore inatteso: {exc}"
            end = time.monotonic()
            tps = (n - 1) / (end - t_first) if t_first and n > 1 and end > t_first else None
            post(self._finish_reply, reply, "".join(chunks), tps, error)

        def _stream_update(self, reply: ChatMessage, text: str, tps: Optional[float]) -> None:
            reply.set_content(text)
            self.query_one("#chat-scroll", VerticalScroll).scroll_end(animate=False)
            if tps:
                self._set_info(tps)

        def _finish_reply(self, reply: ChatMessage, text: str, tps: Optional[float],
                          error: Optional[str]) -> None:
            self.busy = False
            if error and not text:
                reply.remove()
                self.messages.pop()  # drop unanswered user message
                self._add("system", error)
            else:
                reply.set_content(text + ("\n\n*(interrotto)*" if self.stop_event.is_set() else ""))
                self.messages.append({"role": "assistant", "content": text})
                if error:
                    self._add("system", error)
            if tps:
                self._set_info(tps)
            self.query_one("#chat-scroll", VerticalScroll).scroll_end(animate=False)
            self.query_one("#chat-input", Input).focus()

        def action_stop_generation(self) -> None:
            if self.busy:
                self.stop_event.set()

        def action_new_chat(self) -> None:
            if self.busy:
                self.stop_event.set()
            self.messages = []
            self.query_one("#chat-scroll", VerticalScroll).remove_children()
            self._add("system", "Nuova conversazione.")

    # ------------------------------------------------------------------
    # App
    # ------------------------------------------------------------------

    class PulsarApp(App):
        """Pulsar Textual application."""

        TITLE = "PULSAR"
        SUB_TITLE = TAGLINE
        CSS = """
        Screen { background: $surface; }
        .title { color: $accent; margin: 0 0 1 0; }
        .buttons { height: auto; margin-top: 1; }
        .buttons Button { margin-right: 2; }

        #splash { align: center middle; height: 1fr; }
        #banner { width: 100%; content-align: center middle; text-align: center; }
        #tagline { width: 100%; text-align: center; margin-bottom: 1; }
        #splash-status { width: 100%; text-align: center; margin-bottom: 1; }
        #menu { height: auto; width: auto; }
        #menu Button { margin: 0 1; }

        #scan-body, #models-body, #dl-body { padding: 1 2; height: 1fr; }
        #scan-progress { margin-bottom: 1; }
        #scan-table { height: auto; max-height: 60%; border: round $primary; }
        #scan-log { height: 1fr; border: round $panel; margin-top: 1; }

        #models-table { height: 1fr; border: round $primary; }
        #model-desc { height: auto; min-height: 4; border: round $panel; padding: 0 1; margin-top: 1; }

        #dl-progress { margin: 1 0; }
        #dl-log { height: 1fr; border: round $panel; }

        #chat-info { height: 1; padding: 0 1; background: $panel; }
        #chat-scroll { height: 1fr; padding: 0 1; }
        #chat-input-row { height: auto; padding: 0 1; }
        #chat-input { width: 1fr; }
        .msg { height: auto; margin: 1 0 0 0; padding: 0 1; border: round $panel; }
        .msg.user { border: round $success; margin-left: 8; }
        .msg.assistant { border: round $accent; margin-right: 4; }
        .msg.system { border: dashed $warning; color: $text-muted; }
        """

        BINDINGS = [
            Binding("f1", "goto('home')", "Home"),
            Binding("f2", "goto('scan')", "Scan"),
            Binding("f3", "goto('models')", "Modelli"),
            Binding("f4", "goto('chat')", "Chat"),
            Binding("ctrl+q", "quit", "Esci", priority=True),
        ]

        def __init__(self) -> None:
            super().__init__()
            self.scan_result: Optional[dict[str, Any]] = None
            self.selected_model: Optional[dict[str, Any]] = None

        def on_mount(self) -> None:
            self.push_screen(SplashScreen())

        def goto(self, name: str) -> None:
            """Navigate to a top-level screen, keeping Splash at the bottom."""
            factories = {"scan": ScanScreen, "models": ModelsScreen, "chat": ChatScreen}
            # screen_stack[0] is the default screen, [1] the splash.
            while len(self.screen_stack) > 2:
                self.pop_screen()
            if name in factories:
                self.push_screen(factories[name]())

        def action_goto(self, name: str) -> None:
            """Key-binding wrapper for :meth:`goto`."""
            self.goto(name)

        async def action_pop_screen(self) -> None:
            """Go back, but never pop the splash screen."""
            if len(self.screen_stack) > 2:
                self.pop_screen()


def run() -> None:
    """Start the TUI (prints a clear message if Textual is missing)."""
    if not TEXTUAL_OK:
        print(f"Textual non disponibile ({_IMPORT_ERROR}). Installa con: pip install -r requirements.txt")
        print("In alternativa usa la CLI: python -m launcher.main chat")
        sys.exit(1)
    try:
        PulsarApp().run()
    except Exception as exc:  # noqa: BLE001
        log.exception("TUI crashed")
        print(f"La TUI si e' chiusa per un errore: {exc}\nDettagli in {config.log_path()}")
        sys.exit(1)


main = run

if __name__ == "__main__":
    run()
