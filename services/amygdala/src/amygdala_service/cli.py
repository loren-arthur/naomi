"""CLI entrypoint: `naomi-amygdala` or `python -m amygdala_service`."""

from __future__ import annotations

import argparse
import logging

import uvicorn

from .config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(prog="naomi-amygdala")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument(
        "--use-mock-trunk",
        action="store_true",
        help="Use the deterministic mock trunk instead of RWKV-7.",
    )
    parser.add_argument("--trunk-repo", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--log-level", default="info", choices=["debug", "info", "warning", "error"]
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    settings = Settings.from_env()
    if args.use_mock_trunk:
        settings.use_mock_trunk = True
    if args.trunk_repo:
        settings.trunk_repo = args.trunk_repo
    if args.device:
        settings.device = args.device
    if args.host:
        settings.host = args.host
    if args.port:
        settings.port = args.port

    # Stash settings on the runtime module so the factory picks them up
    # when uvicorn imports the app.
    from . import _runtime
    _runtime.SETTINGS = settings

    uvicorn.run(
        "amygdala_service._runtime:app_factory",
        host=settings.host,
        port=settings.port,
        log_level=args.log_level,
        reload=False,
        factory=True,
    )


if __name__ == "__main__":
    main()
