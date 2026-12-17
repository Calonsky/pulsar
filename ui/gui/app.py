"""CustomTkinter GUI for Pulsar."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Optional

import customtkinter as ctk

_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

SIDEBAR_W = 210
ACCENT = "#7C3AED"
GREEN = "#10B981"
RED = "#EF4444"


class PulsarApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Pulsar")
        self.geometry("1120x740")
        self.minsize(900, 600)
        self.configure(fg_color=("#f5f5f5", "#0f0f1a"))

        self._scan_result: Optional[dict] = None
        self._models: list[dict] = []
        self._selected_model: Optional[dict] = None
        self._chat_history: list[dict] = []
        self._server_running = False
        self._streaming = False

        self._build_layout()
        self._show_frame("scan")
        self.after(400, self._auto_scan)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ layout

    def _build_layout(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Sidebar
        self.sidebar = ctk.CTkFrame(self, width=SIDEBAR_W, corner_radius=0,
                                    fg_color=("#e8e8f0", "#13131f"))
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)
        self.sidebar.grid_rowconfigure(9, weight=1)

        ctk.CTkLabel(self.sidebar, text="⚡ PULSAR",
                     font=ctk.CTkFont(size=22, weight="bold"),
                     text_color=ACCENT).grid(row=0, column=0, pady=(28, 2), padx=20, sticky="w")
        ctk.CTkLabel(self.sidebar, text="Local AI Engine",
                     font=ctk.CTkFont(size=11), text_color="gray50"
                     ).grid(row=1, column=0, padx=20, pady=(0, 20), sticky="w")

        self._nav: dict[str, ctk.CTkButton] = {}
        for key, icon, label in [
            ("scan",     "💻", "Hardware"),
            ("models",   "📦", "Models"),
            ("chat",     "💬", "Chat"),
            ("settings", "⚙️",  "Settings"),
        ]:
            btn = ctk.CTkButton(
                self.sidebar, text=f"  {icon}  {label}", anchor="w",
                height=44, corner_radius=10, fg_color="transparent",
                hover_color=("#d8d8e8", "#1e1e3a"),
                font=ctk.CTkFont(size=14),
                command=lambda k=key: self._show_frame(k),
            )
            btn.grid(sticky="ew", padx=10, pady=2)
            self._nav[key] = btn

        self.status_label = ctk.CTkLabel(
            self.sidebar, text="● Idle",
            font=ctk.CTkFont(size=11), text_color="gray50")
        self.status_label.grid(row=9, column=0, padx=16, pady=16, sticky="sw")

        # Content
        self.content = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        self._frames: dict[str, ctk.CTkFrame] = {
            "scan":     self._build_scan_frame(),
            "models":   self._build_models_frame(),
            "chat":     self._build_chat_frame(),
            "settings": self._build_settings_frame(),
        }

    def _show_frame(self, name: str):
        for f in self._frames.values():
            f.grid_remove()
        self._frames[name].grid(row=0, column=0, sticky="nsew", padx=20, pady=20)
        for k, btn in self._nav.items():
            btn.configure(fg_color=(("#d0d0e8", "#1e1e3a") if k == name else "transparent"))

    def _set_status(self, text: str, color: str = "gray50"):
        self.status_label.configure(text=text, text_color=color)

    # ------------------------------------------------------------------ scan

    def _build_scan_frame(self) -> ctk.CTkFrame:
        f = ctk.CTkFrame(self.content, corner_radius=16)
        f.grid_columnconfigure(0, weight=1)
        f.grid_rowconfigure(4, weight=1)

        ctk.CTkLabel(f, text="Hardware Scan",
                     font=ctk.CTkFont(size=24, weight="bold")
                     ).grid(row=0, column=0, pady=(24, 2), padx=24, sticky="w")
        ctk.CTkLabel(f, text="Detecting the best inference backend for your machine",
                     text_color="gray50").grid(row=1, column=0, padx=24, pady=(0, 16), sticky="w")

        self.scan_bar = ctk.CTkProgressBar(f, height=8)
        self.scan_bar.grid(row=2, column=0, padx=24, sticky="ew")
        self.scan_bar.set(0)

        self.scan_msg = ctk.CTkLabel(f, text="Waiting…", text_color="gray50",
                                     font=ctk.CTkFont(size=12))
        self.scan_msg.grid(row=3, column=0, padx=24, pady=(6, 8), sticky="w")

        self.scan_box = ctk.CTkTextbox(f, font=ctk.CTkFont(family="Courier New", size=12))
        self.scan_box.grid(row=4, column=0, padx=24, pady=(0, 8), sticky="nsew")
        self.scan_box.configure(state="disabled")

        btn_row = ctk.CTkFrame(f, fg_color="transparent")
        btn_row.grid(row=5, column=0, padx=24, pady=(4, 20), sticky="w")
        self.scan_btn = ctk.CTkButton(btn_row, text="Rescan", width=110, command=self._auto_scan)
        self.scan_btn.pack(side="left")
        self.to_models_btn = ctk.CTkButton(
            btn_row, text="Choose Model →", width=160,
            command=lambda: self._show_frame("models"), state="disabled")
        self.to_models_btn.pack(side="left", padx=8)
        return f

    def _auto_scan(self):
        self.scan_btn.configure(state="disabled")
        self.to_models_btn.configure(state="disabled")
        self.scan_bar.set(0)
        self._set_status("⏳ Scanning…", "gray50")
        self._scan_set_text("Starting hardware scan…\n")
        threading.Thread(target=self._run_scan, daemon=True).start()

    def _run_scan(self):
        try:
            from launcher.scanner import scan, format_report
        except ImportError as e:
            self.after(0, lambda: self._scan_set_text(f"Import error: {e}"))
            return

        def progress(step, total, msg, _partial):
            self.after(0, lambda s=step, t=total, m=msg: (
                self.scan_bar.set(s / t if t else 0),
                self.scan_msg.configure(text=m),
                self._scan_append(f"[{s}/{t}] {m}\n"),
            ))

        result = scan(progress=progress, disk_test_mb=50)
        self._scan_result = result
        self.after(0, lambda: self._scan_done(result))

    def _scan_done(self, result):
        from launcher.scanner import format_report
        self.scan_bar.set(1.0)
        self.scan_msg.configure(text="Scan complete ✓")
        self._scan_set_text(format_report(result))
        self.scan_btn.configure(state="normal")
        self.to_models_btn.configure(state="normal")
        self._set_status("● Ready", GREEN)
        self._load_models()

    def _scan_set_text(self, t: str):
        self.scan_box.configure(state="normal")
        self.scan_box.delete("1.0", "end")
        self.scan_box.insert("end", t)
        self.scan_box.configure(state="disabled")

    def _scan_append(self, t: str):
        self.scan_box.configure(state="normal")
        self.scan_box.insert("end", t)
        self.scan_box.see("end")
        self.scan_box.configure(state="disabled")

    # ------------------------------------------------------------------ models

    def _build_models_frame(self) -> ctk.CTkFrame:
        f = ctk.CTkFrame(self.content, corner_radius=16)
        f.grid_columnconfigure(0, weight=1)
        f.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(f, text="Models",
                     font=ctk.CTkFont(size=24, weight="bold")
                     ).grid(row=0, column=0, pady=(24, 2), padx=24, sticky="w")
        ctk.CTkLabel(f, text="Download and select a model to run locally",
                     text_color="gray50").grid(row=1, column=0, padx=24, pady=(0, 12), sticky="w")

        self.models_scroll = ctk.CTkScrollableFrame(f, corner_radius=12)
        self.models_scroll.grid(row=2, column=0, padx=24, sticky="nsew")
        self.models_scroll.grid_columnconfigure(0, weight=1)

        # Download progress bar (hidden by default)
        self._dl_frame = ctk.CTkFrame(f, fg_color="transparent")
        self._dl_frame.grid(row=3, column=0, padx=24, pady=(8, 0), sticky="ew")
        self._dl_label = ctk.CTkLabel(self._dl_frame, text="", text_color="gray50",
                                      font=ctk.CTkFont(size=12))
        self._dl_label.pack(anchor="w")
        self._dl_bar = ctk.CTkProgressBar(self._dl_frame, height=8)
        self._dl_bar.pack(fill="x", pady=(4, 0))
        self._dl_bar.set(0)
        self._dl_frame.grid_remove()

        btn_row = ctk.CTkFrame(f, fg_color="transparent")
        btn_row.grid(row=4, column=0, padx=24, pady=16, sticky="w")
        self.start_btn = ctk.CTkButton(btn_row, text="▶  Start Chat", width=160,
                                       command=self._start_and_chat, state="disabled")
        self.start_btn.pack(side="left")
        return f

    def _load_models(self):
        try:
            from launcher.catalog import load_catalog, get_compatible_models
            models = get_compatible_models(self._scan_result) if self._scan_result else load_catalog()
        except Exception:
            try:
                from launcher.catalog import load_catalog
                models = load_catalog()
            except Exception:
                models = []
        self._models = models
        self.after(0, lambda: self._render_models(models))

    def _render_models(self, models: list):
        for w in self.models_scroll.winfo_children():
            w.destroy()
        if not models:
            ctk.CTkLabel(self.models_scroll, text="No models found.",
                         text_color="gray50").pack(pady=20)
            return
        from launcher.config import load as load_config
        cfg = load_config()
        model_dir = Path(cfg.get("model_dir", Path.home() / ".pulsar" / "models"))
        for model in models:
            self._add_model_card(model, model_dir)

    def _add_model_card(self, model: dict, model_dir: Path):
        card = ctk.CTkFrame(self.models_scroll, corner_radius=12,
                            fg_color=("#ebebf5", "#1a1a2e"))
        card.pack(fill="x", pady=5)
        card.grid_columnconfigure(0, weight=1)

        top = ctk.CTkFrame(card, fg_color="transparent")
        top.grid(row=0, column=0, columnspan=2, padx=16, pady=(14, 4), sticky="ew")

        name = model.get("name", model.get("id", "Unknown"))
        mtype = model.get("type", "")
        badge_color = ACCENT if mtype == "MoE" else "#2563EB"
        ctk.CTkLabel(top, text=name,
                     font=ctk.CTkFont(size=14, weight="bold")).pack(side="left")
        ctk.CTkLabel(top, text=f" {mtype} ",
                     font=ctk.CTkFont(size=10), text_color=badge_color,
                     fg_color=(("#ddd8ff", "#2d1b69")), corner_radius=4
                     ).pack(side="left", padx=8)

        size = model.get("size_gb", "?")
        ram = model.get("ram_min_gb", "?")
        est = model.get("tokens_per_sec_estimate", {})
        tps_vals = list(est.values()) if isinstance(est, dict) else []
        tps_str = f"~{max(tps_vals)} tok/s" if tps_vals else "?"

        ctk.CTkLabel(card,
                     text=f"💾 {size} GB  •  🧠 Min {ram} GB RAM  •  ⚡ {tps_str}",
                     text_color="gray50", font=ctk.CTkFont(size=12)
                     ).grid(row=1, column=0, padx=16, pady=(0, 12), sticky="w")

        fname = model.get("filename", "")
        local_path = model_dir / fname if fname else None
        downloaded = bool(local_path and local_path.exists())

        btns = ctk.CTkFrame(card, fg_color="transparent")
        btns.grid(row=0, column=1, rowspan=2, padx=12, pady=8, sticky="e")

        if downloaded:
            ctk.CTkLabel(btns, text="✓ Ready", text_color=GREEN,
                         font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=8)
            ctk.CTkButton(btns, text="Select", width=90,
                          command=lambda m=model: self._select_model(m)).pack(side="left")
        else:
            ctk.CTkButton(btns, text="⬇ Download", width=120,
                          command=lambda m=model: self._download_model(m)).pack(side="left")

    def _select_model(self, model: dict):
        # Double-check the file is on disk (defensive: button should only appear when downloaded).
        from launcher.config import load as load_config
        cfg = load_config()
        model_dir = Path(cfg.get("model_dir", Path.home() / ".pulsar" / "models"))
        fname = model.get("filename", "")
        if fname and not (model_dir / fname).exists():
            self._set_status("⚠ Scarica prima il modello", RED)
            return

        self._selected_model = model
        self.start_btn.configure(state="normal")
        name = model.get("name", "?")
        self._set_status(f"● {name}", GREEN)
        self.chat_header_label.configure(text=f"💬  {name}")
        self._show_frame("chat")

    def _download_model(self, model: dict):
        from launcher.config import load as load_config
        cfg = load_config()
        model_dir = Path(cfg.get("model_dir", Path.home() / ".pulsar" / "models"))
        model_dir.mkdir(parents=True, exist_ok=True)

        self._dl_frame.grid()
        self._dl_label.configure(text=f"Downloading {model.get('name', '?')}…", text_color="gray50")
        self._dl_bar.set(0)

        def on_progress(downloaded_bytes: int, total_bytes: int, speed: float):
            if total_bytes > 0:
                pct = downloaded_bytes / total_bytes
                mb_s = speed / 1_048_576 if speed else 0
                self.after(0, lambda p=pct, s=mb_s: (
                    self._dl_bar.set(p),
                    self._dl_label.configure(
                        text=f"Downloading {model.get('name', '?')}… {p*100:.1f}%  ({s:.1f} MB/s)"),
                ))

        def run():
            try:
                from launcher.downloader import download_model
                download_model(model, model_dir, progress_callback=on_progress)
                self.after(0, lambda: self._download_done(model))
            except Exception as e:
                self.after(0, lambda: self._dl_label.configure(
                    text=f"Error: {e}", text_color=RED))

        threading.Thread(target=run, daemon=True).start()

    def _download_done(self, model: dict):
        self._dl_bar.set(1.0)
        self._dl_label.configure(text=f"✓ {model.get('name', '?')} downloaded!", text_color=GREEN)
        self._load_models()

    # ------------------------------------------------------------------ chat

    def _build_chat_frame(self) -> ctk.CTkFrame:
        f = ctk.CTkFrame(self.content, corner_radius=16)
        f.grid_columnconfigure(0, weight=1)
        f.grid_rowconfigure(1, weight=1)

        # Header
        header = ctk.CTkFrame(f, height=56, corner_radius=0,
                               fg_color=("#e0e0f0", "#0d0d1f"))
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(0, weight=1)
        self.chat_header_label = ctk.CTkLabel(
            header, text="💬  No model selected",
            font=ctk.CTkFont(size=14, weight="bold"))
        self.chat_header_label.grid(row=0, column=0, padx=16, sticky="w")
        self.tps_label = ctk.CTkLabel(
            header, text="", text_color="gray50",
            font=ctk.CTkFont(size=11))
        self.tps_label.grid(row=0, column=1, padx=16, sticky="e")

        # Messages
        self.chat_box = ctk.CTkTextbox(f, font=ctk.CTkFont(size=13), wrap="word",
                                       fg_color=("#fafafa", "#0a0a14"))
        self.chat_box.grid(row=1, column=0, padx=12, pady=8, sticky="nsew")
        self.chat_box.configure(state="disabled")
        self.chat_box.tag_config("user", foreground="#60A5FA")
        self.chat_box.tag_config("assistant", foreground=ACCENT)
        self.chat_box.tag_config("system", foreground="gray")

        # Input
        input_row = ctk.CTkFrame(f, fg_color="transparent")
        input_row.grid(row=2, column=0, padx=12, pady=(0, 16), sticky="ew")
        input_row.grid_columnconfigure(0, weight=1)

        self.chat_input = ctk.CTkEntry(
            input_row, placeholder_text="Type a message and press Enter…",
            height=42, font=ctk.CTkFont(size=13))
        self.chat_input.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.chat_input.bind("<Return>", lambda _: self._send_message())

        self.send_btn = ctk.CTkButton(input_row, text="Send", width=84, height=42,
                                      command=self._send_message)
        self.send_btn.grid(row=0, column=1)

        self.new_chat_btn = ctk.CTkButton(
            input_row, text="New", width=84, height=42,
            fg_color=("gray75", "gray25"), hover_color=("gray65", "gray35"),
            command=self._new_chat)
        self.new_chat_btn.grid(row=0, column=2, padx=(6, 0))

        self.stop_engine_btn = ctk.CTkButton(
            input_row, text="Stop", width=84, height=42,
            fg_color=RED, hover_color="#B91C1C",
            command=self._stop_server)
        self.stop_engine_btn.grid(row=0, column=3, padx=(6, 0))
        return f

    def _start_and_chat(self):
        if not self._selected_model:
            return
        self._show_frame("chat")
        if not self._server_running:
            threading.Thread(target=self._run_start_server, daemon=True).start()

    def _run_start_server(self):
        self.after(0, lambda: self._chat_append_sys("Starting inference engine…"))
        try:
            from launcher.server import start_server, wait_ready
            from launcher.config import load as load_config, save as save_config

            cfg = dict(load_config())
            if self._selected_model:
                model_dir = Path(cfg.get("model_dir", Path.home() / ".pulsar" / "models"))
                fname = self._selected_model.get("filename", "")
                model_path = model_dir / fname if fname else None

                # Guard: make sure the model file is actually on disk before trying to start.
                if not model_path or not model_path.exists():
                    name = self._selected_model.get("name", fname or "?")
                    self.after(0, lambda n=name: self._chat_append_sys(
                        f"❌ Modello non trovato: {n}\n"
                        "  Vai su 'Models' e clicca '⬇ Download' per scaricarlo prima."))
                    return

                cfg["model_path"] = str(model_path)
                cfg["model_id"] = self._selected_model.get("id", "pulsar")
                # Use Metal on Mac ARM
                import platform
                if platform.system() == "Darwin" and platform.machine() == "arm64":
                    cfg.setdefault("gpu_layers", 999)
                save_config(cfg)

            result = start_server(cfg)
            if not result.get("success"):
                err = result.get("error", "Unknown error")
                self.after(0, lambda: self._chat_append_sys(f"❌ {err}"))
                return

            def on_wait(elapsed, _status):
                self.after(0, lambda e=elapsed: self.tps_label.configure(
                    text=f"Loading… {e:.0f}s"))

            ready = wait_ready(timeout=180, progress=on_wait)
            if ready:
                self._server_running = True
                self.after(0, lambda: (
                    self._chat_append_sys("✓ Engine ready! Start chatting."),
                    self.tps_label.configure(text="● Running"),
                ))
            else:
                self.after(0, lambda: self._chat_append_sys(
                    "❌ Engine failed to start. Check ~/.pulsar/server.log"))
        except Exception as e:
            self.after(0, lambda: self._chat_append_sys(f"Error: {e}"))

    def _send_message(self):
        text = self.chat_input.get().strip()
        if not text or self._streaming:
            return
        self.chat_input.delete(0, "end")
        self._chat_append("You", text)
        self._chat_history.append({"role": "user", "content": text})
        self.send_btn.configure(state="disabled")
        self._streaming = True
        threading.Thread(target=self._stream_reply, daemon=True).start()

    def _stream_reply(self):
        try:
            from launcher.server import chat_stream
            parts: list[str] = []
            t0 = time.time()
            self.after(0, lambda: self._chat_append("Pulsar", ""))
            for chunk in chat_stream(self._chat_history):
                parts.append(chunk)
                self.after(0, lambda c=chunk: self._chat_append_last(c))
            elapsed = time.time() - t0
            tps = len(parts) / elapsed if elapsed > 0 else 0
            self.after(0, lambda t=tps: self.tps_label.configure(text=f"⚡ {t:.1f} tok/s"))
            self._chat_history.append({"role": "assistant", "content": "".join(parts)})
        except Exception as e:
            self.after(0, lambda: self._chat_append_sys(f"Error: {e}"))
        finally:
            self._streaming = False
            self.after(0, lambda: self.send_btn.configure(state="normal"))

    def _chat_append(self, role: str, text: str):
        self.chat_box.configure(state="normal")
        if role == "You":
            self.chat_box.insert("end", f"\n{'─' * 44}\n")
            self.chat_box.insert("end", "You\n", "user")
        elif role == "Pulsar":
            self.chat_box.insert("end", "Pulsar\n", "assistant")
        self.chat_box.insert("end", text)
        self.chat_box.see("end")
        self.chat_box.configure(state="disabled")

    def _chat_append_last(self, text: str):
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", text)
        self.chat_box.see("end")
        self.chat_box.configure(state="disabled")

    def _chat_append_sys(self, text: str):
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", f"\n[System] {text}\n", "system")
        self.chat_box.see("end")
        self.chat_box.configure(state="disabled")

    def _new_chat(self):
        self._chat_history.clear()
        self.chat_box.configure(state="normal")
        self.chat_box.delete("1.0", "end")
        self.chat_box.configure(state="disabled")

    def _stop_server(self):
        def run():
            from launcher.server import stop_server
            stop_server()
            self._server_running = False
            self.after(0, lambda: (
                self.tps_label.configure(text="● Stopped"),
                self._chat_append_sys("Engine stopped."),
            ))
        threading.Thread(target=run, daemon=True).start()

    # ------------------------------------------------------------------ settings

    def _build_settings_frame(self) -> ctk.CTkFrame:
        f = ctk.CTkFrame(self.content, corner_radius=16)
        f.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(f, text="Settings",
                     font=ctk.CTkFont(size=24, weight="bold")
                     ).grid(row=0, column=0, pady=(24, 20), padx=24, sticky="w")

        for row, (label, attr, default, values) in enumerate([
            ("Context size (tokens)", "ctx_var", "4096", None),
            ("Backend", "backend_var", "auto", ["auto", "cuda", "vulkan", "cpu", "metal"]),
        ], start=1):
            ctk.CTkLabel(f, text=label, text_color="gray50"
                         ).grid(row=row * 2 - 1, column=0, padx=24, sticky="w")
            var = ctk.StringVar(value=default)
            setattr(self, attr, var)
            if values:
                widget = ctk.CTkOptionMenu(f, variable=var, values=values, width=160)
            else:
                widget = ctk.CTkEntry(f, textvariable=var, width=120)
            widget.grid(row=row * 2, column=0, padx=24, pady=(4, 12), sticky="w")

        ctk.CTkButton(f, text="Save Settings", width=140,
                      command=self._save_settings).grid(row=6, column=0, padx=24, pady=4, sticky="w")

        ctk.CTkFrame(f, height=1, fg_color="gray30").grid(
            row=7, column=0, padx=24, pady=20, sticky="ew")

        for row, text in enumerate([
            "Model directory:  ~/.pulsar/models/",
            "Config file:       ~/.pulsar/config.json",
            "Engine log:       ~/.pulsar/server.log",
        ], start=8):
            ctk.CTkLabel(f, text=text, text_color="gray50",
                         font=ctk.CTkFont(size=11)
                         ).grid(row=row, column=0, padx=24, pady=1, sticky="w")
        return f

    def _save_settings(self):
        try:
            from launcher.config import load as load_config, save as save_config
            cfg = load_config()
            cfg["context_size"] = int(self.ctx_var.get())
            b = self.backend_var.get()
            if b == "auto":
                cfg.pop("backend", None)
            else:
                cfg["backend"] = b
            save_config(cfg)
            self._set_status("✓ Saved", GREEN)
        except Exception as e:
            self._set_status(f"Error: {e}", RED)

    # ------------------------------------------------------------------ close

    def _on_close(self):
        if self._server_running:
            try:
                from launcher.server import stop_server
                stop_server()
            except Exception:
                pass
        self.destroy()
