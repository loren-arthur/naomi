"""Runtime-bound app for uvicorn's import string.

`cli.py` sets module-level overrides here before launching uvicorn. When
uvicorn (in the same process) imports `amygdala_service._runtime:app`,
`get_app()` is called and uses the prepared settings.
"""

from __future__ import annotations

from typing import Optional

from .app import create_app
from .config import Settings

SETTINGS: Optional[Settings] = None
_APP = None


def get_app():
    global _APP
    if _APP is None:
        _APP = create_app(SETTINGS)
    return _APP


# uvicorn factory mode: pass `--factory` and use this attr.
def app_factory():
    return get_app()


# Direct attribute also works for non-factory imports; created lazily on
# first attribute access via __getattr__.
def __getattr__(name):  # pragma: no cover - thin shim
    if name == "app":
        return get_app()
    raise AttributeError(name)
