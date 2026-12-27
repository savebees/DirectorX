from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from directorx.config import AppConfig
from directorx.workbench import MediaWorkbench
from directorx.workbench.api import create_server


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(
        prog="python -m directorx.cli.workbench",
        description="Open the local DirectorX media workbench in a browser",
    )
    value.add_argument(
        "--library",
        type=Path,
        default=None,
        help="Media library directory (default: paths.media_dir)",
    )
    value.add_argument("--config", type=Path, default=Path("config.toml"))
    value.add_argument(
        "--host", default="127.0.0.1", help="Bind address (default: localhost only)"
    )
    value.add_argument("--port", type=int, default=8787)
    value.add_argument("--no-browser", action="store_true")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.library is not None:
        root = args.library
    elif args.config.is_file():
        config = AppConfig.load(args.config)
        root = config.resolve(config.paths.media_dir)
    else:
        root = Path("media")
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser().error(
            "The workbench accepts local connections only; use --host 127.0.0.1"
        )
    workbench = MediaWorkbench(root)
    server = create_server(workbench, host=args.host, port=args.port, quiet=False)
    host, port = server.server_address[:2]
    url = f"http://{'127.0.0.1' if host in {'127.0.0.1', '0.0.0.0'} else host}:{port}/"
    print(f"DirectorX workbench: {url}", flush=True)
    print(f"Media library: {workbench.library.root}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        workbench.close()


if __name__ == "__main__":
    main()
