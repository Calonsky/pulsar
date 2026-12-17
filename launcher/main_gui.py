"""GUI entry point for Pulsar."""
import sys
from pathlib import Path

# In a PyInstaller bundle sys._MEIPASS holds extracted resources.
if getattr(sys, "frozen", False):
    _root = Path(sys._MEIPASS)  # type: ignore[attr-defined]
else:
    _root = Path(__file__).resolve().parent.parent

if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))


def main() -> None:
    from ui.gui.app import PulsarApp
    app = PulsarApp()
    app.mainloop()


if __name__ == "__main__":
    main()
