"""Smoke tests for `naomi-merge` argparse + tool resolution.

The full pipeline depends on heavy ML infra (transformers, peft) and
external llama.cpp binaries; we don't exercise the merge itself. We
verify:

1. The CLI parses arguments and reports a clear error when the llama.cpp
   tools aren't available.
2. The convert-script / quantize-bin resolution falls back through the
   documented locations.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from naomi_trainer.merge_and_quantize import (
    _resolve_convert_script,
    _resolve_quantize_bin,
    main,
)


def test_resolve_convert_script_errors_when_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("NAOMI_LLAMA_CPP_DIR", raising=False)
    # Point HOME at an empty dir so the home-dir fallback also misses.
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError) as exc:
        _resolve_convert_script(None)
    assert "convert_hf_to_gguf.py" in str(exc.value)


def test_resolve_convert_script_finds_via_env(tmp_path, monkeypatch):
    fake_repo = tmp_path / "llama.cpp"
    fake_repo.mkdir()
    (fake_repo / "convert_hf_to_gguf.py").write_text("# fake\n")
    monkeypatch.setenv("NAOMI_LLAMA_CPP_DIR", str(fake_repo))
    out = _resolve_convert_script(None)
    assert out == fake_repo / "convert_hf_to_gguf.py"


def test_resolve_quantize_bin_errors_when_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("NAOMI_LLAMA_CPP_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    # Override PATH to a dir we know lacks llama-quantize.
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FileNotFoundError) as exc:
        _resolve_quantize_bin(None, None)
    assert "llama-quantize" in str(exc.value)


def test_cli_errors_clearly_without_tools(tmp_path, monkeypatch):
    monkeypatch.delenv("NAOMI_LLAMA_CPP_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        main(
            [
                "--base-model",
                "fake/model",
                "--adapter-dir",
                str(adapter),
                "--output-gguf",
                str(tmp_path / "out.gguf"),
            ]
        )
