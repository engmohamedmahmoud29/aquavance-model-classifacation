#!/usr/bin/env python3
"""Start the local waste-classification dashboard.

Usage
-----
    python run_dashboard.py                 # http://127.0.0.1:8000
    python run_dashboard.py --port 8080     # another port
    python run_dashboard.py --open          # also open the browser

The server binds to loopback by default. Every frame is classified in this
process with the checkpoint in ``artifacts/``; nothing is sent anywhere.
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.settings import DashboardSettings  # noqa: E402


def _port_is_free(host: str, port: int) -> bool:
    """Return True when nothing is listening on ``host:port``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description="Local waste-classification dashboard")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="port (default 8000)")
    parser.add_argument("--open", action="store_true", help="open the browser on start")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch threads (default 2)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Check the artefacts, print the URL and serve until Ctrl+C."""
    args = _parse_args(argv)
    settings = DashboardSettings(host=args.host, port=args.port, inference_threads=max(1, args.threads))

    missing = settings.missing_artifacts()
    if missing:
        print("Cannot start: required files are missing.")
        for name in missing:
            print(f"  - {name}: {getattr(settings, name)}")
        print("\nRun the training notebook first to produce the checkpoint and reports.")
        return 1

    if not _port_is_free(args.host, args.port):
        print(f"Port {args.port} is in use. Try: python run_dashboard.py --port {args.port + 1}")
        return 1

    url = f"http://{args.host}:{args.port}"
    print("=" * 58)
    print("  Local classification dashboard")
    print("=" * 58)
    print(f"  Model      : {settings.checkpoint.name}")
    print(f"  Server     : {url}")
    print(f"  API docs   : {url}/api/docs")
    print("  Stop       : Ctrl+C")
    print("=" * 58, flush=True)

    if args.open:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    import uvicorn

    uvicorn.run("app.main:app", host=args.host, port=args.port, log_level="info", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
