"""Start with: python run.py  (or python run.py --demo)."""

import argparse
import socket
import sys
import threading
import time
import urllib.request
import webbrowser


def open_when_ready(url: str, stop: threading.Event):
    for _ in range(60):
        if stop.is_set():
            return
        try:
            # A normal GET has no model-loading side effects.
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            pass
        stop.wait(0.5)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run your local Contract RAG Assistant.")
    parser.add_argument("--demo", action="store_true", help="Try keyword retrieval and excerpts without downloading models.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically.")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a port between 1024 and 65535.")
    if not (3, 11) <= sys.version_info[:2] < (3, 14):
        print("Use Python 3.11, 3.12 or 3.13. Python 3.12 is recommended.")
        return 1
    try:
        with socket.socket() as check:
            check.bind(("127.0.0.1", args.port))
    except OSError:
        print(f"Port {args.port} is already in use. Close the other app or run: python run.py --port {args.port + 1}")
        return 1
    try:
        import uvicorn
        from app.config import load_settings
        from app.main import create_app
        settings = load_settings(demo=args.demo)
        app = create_app(settings)
    except Exception as exc:
        print(f"The app could not start: {exc}")
        print("Check config.toml and run setup_windows.bat if packages are missing.")
        return 1
    url = f"http://127.0.0.1:{args.port}"
    print(f"\nContract RAG Assistant — {'DEMO (no LLM)' if args.demo else 'LOCAL MODELS'}")
    print(f"Open {url}\nKeep this terminal open. Press Ctrl+C to stop.\n")
    stop = threading.Event()
    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(url, stop), daemon=True).start()
    try:
        uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
    finally:
        stop.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
