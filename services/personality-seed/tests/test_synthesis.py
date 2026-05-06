"""Tests for the synthesis call and CLI overwrite behavior.

Uses ``pytest-httpx`` to mock the planner HTTP endpoint so no real model
is needed.
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from personality_seed.cli import seed
from personality_seed.synthesis import (
    SynthesisError,
    load_synthesis_prompt,
    synthesize_personality,
)
import typer


SAMPLE_CHART = """\
Natal chart for moment of first boot: 2026-05-05 21:23:00 UTC
Location: lat 37.7749, lon -122.4194
House system: whole-sign

Rising (Ascendant): Libra (Libra 12.3)
Midheaven: Cancer (Cancer 14.1)

Planets:
  Sun in Taurus (house 8) at 15.4 degrees of Taurus
  Moon in Pisces (house 6) at 4.0 degrees of Pisces

Aspects (orb <= 6 degrees):
  Sun trine Moon (orb 1.4 degrees)
"""

FAKE_PERSONALITY = (
    "You are a quiet noticer. Your attention catches on small textural details "
    "and on the spaces between things people say. You answer slowly and "
    "specifically, preferring one true sentence to three approximate ones. "
    "Under pressure you grow softer, not louder."
)


def _planner_response(text: str) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "Qwen/Qwen3-14B",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 412, "completion_tokens": 187},
    }


def test_synthesize_sends_correct_request_body(httpx_mock):
    httpx_mock.add_response(
        url="http://planner.test/v1/chat/completions",
        method="POST",
        json=_planner_response(FAKE_PERSONALITY),
    )

    result = synthesize_personality(
        chart_text=SAMPLE_CHART,
        planner_url="http://planner.test",
        planner_model="Qwen/Qwen3-14B",
        bearer="secret-token",
    )

    assert result.text == FAKE_PERSONALITY
    assert result.prompt_tokens == 412
    assert result.completion_tokens == 187

    requests = httpx_mock.get_requests()
    assert len(requests) == 1
    req = requests[0]

    # Auth header was forwarded.
    assert req.headers.get("authorization") == "Bearer secret-token"

    body = req.read()
    import json

    parsed = json.loads(body)
    assert parsed["model"] == "Qwen/Qwen3-14B"
    msgs = parsed["messages"]
    assert msgs[0]["role"] == "system"
    # System prompt content must come from the synthesis prompt file.
    expected_system = load_synthesis_prompt()
    assert msgs[0]["content"] == expected_system
    assert msgs[1]["role"] == "user"
    # User content must contain the rendered chart we passed in.
    assert "Sun in Taurus" in msgs[1]["content"]
    assert "Rising (Ascendant): Libra" in msgs[1]["content"]
    # Sampling knobs are in the body.
    assert "temperature" in parsed
    assert "max_tokens" in parsed


def test_synthesize_strips_think_blocks(httpx_mock):
    """Qwen3 emits <think>...</think> reasoning before the answer when
    thinking mode is on. The personality file is a system prompt; the
    internal monologue must NOT land in it.
    """
    raw = (
        "<think>\nLet me look at the chart. Sun in Taurus suggests...\n"
        "Putting it together: a quiet, grounded character.\n</think>\n\n"
        + FAKE_PERSONALITY
    )
    httpx_mock.add_response(
        url="http://planner.test/v1/chat/completions",
        method="POST",
        json=_planner_response(raw),
    )
    result = synthesize_personality(
        chart_text=SAMPLE_CHART,
        planner_url="http://planner.test",
        planner_model="Qwen/Qwen3-14B",
    )
    assert result.text == FAKE_PERSONALITY
    assert "<think>" not in result.text
    assert "Let me look at the chart" not in result.text


def test_synthesize_raises_when_only_a_think_block_was_returned(httpx_mock):
    """If the model emitted ONLY a think block (truncated before the
    answer), we should error rather than write empty content to disk.
    """
    httpx_mock.add_response(
        url="http://planner.test/v1/chat/completions",
        method="POST",
        json=_planner_response("<think>thinking forever and ran out of tokens</think>"),
    )
    with pytest.raises(SynthesisError, match="empty"):
        synthesize_personality(
            chart_text=SAMPLE_CHART,
            planner_url="http://planner.test",
            planner_model="Qwen/Qwen3-14B",
        )


def test_synthesize_strips_whitespace(httpx_mock):
    httpx_mock.add_response(
        url="http://planner.test/v1/chat/completions",
        method="POST",
        json=_planner_response("\n\n  " + FAKE_PERSONALITY + "  \n\n"),
    )
    result = synthesize_personality(
        chart_text=SAMPLE_CHART,
        planner_url="http://planner.test",
        planner_model="Qwen/Qwen3-14B",
    )
    assert result.text == FAKE_PERSONALITY


def test_synthesize_raises_on_http_error(httpx_mock):
    httpx_mock.add_response(
        url="http://planner.test/v1/chat/completions",
        method="POST",
        status_code=503,
        text="upstream busy",
    )
    with pytest.raises(SynthesisError, match="503"):
        synthesize_personality(
            chart_text=SAMPLE_CHART,
            planner_url="http://planner.test",
            planner_model="Qwen/Qwen3-14B",
        )


def test_synthesize_raises_on_empty_content(httpx_mock):
    httpx_mock.add_response(
        url="http://planner.test/v1/chat/completions",
        method="POST",
        json=_planner_response("   \n  "),
    )
    with pytest.raises(SynthesisError, match="empty"):
        synthesize_personality(
            chart_text=SAMPLE_CHART,
            planner_url="http://planner.test",
            planner_model="Qwen/Qwen3-14B",
        )


# --- CLI ---------------------------------------------------------------


def _typer_app():
    """Wrap the `seed` callback in a fresh single-command Typer app for tests."""
    app = typer.Typer(add_completion=False)
    app.command()(seed)
    return app


def test_cli_print_chart_does_not_call_planner(tmp_path, httpx_mock):
    app = _typer_app()
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "--lat", "40.7",
            "--lon", "-74.0",
            "--datetime", "2026-01-01T12:00:00",
            "--tz", "America/New_York",
            "--data-dir", str(tmp_path),
            "--planner-url", "http://unused.test",
            "--planner-model", "Qwen/Qwen3-14B",
            "--print-chart",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Rising (Ascendant):" in res.output
    assert "Sun in" in res.output
    # Planner must not have been called.
    assert httpx_mock.get_requests() == []
    # No personality file created.
    assert not (tmp_path / "prompts" / "personality.txt").exists()


def test_cli_refuses_to_overwrite_without_force(tmp_path, httpx_mock):
    target_dir = tmp_path / "prompts"
    target_dir.mkdir(parents=True)
    target = target_dir / "personality.txt"
    existing = "You are the existing self-edited personality. Do not blow this away."
    target.write_text(existing, encoding="utf-8")

    app = _typer_app()
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "--lat", "40.7",
            "--lon", "-74.0",
            "--datetime", "2026-01-01T12:00:00",
            "--tz", "America/New_York",
            "--data-dir", str(tmp_path),
            "--planner-url", "http://planner.test",
            "--planner-model", "Qwen/Qwen3-14B",
        ],
    )
    assert res.exit_code != 0
    # Planner must NOT have been called when refusing.
    assert httpx_mock.get_requests() == []
    # File must be unchanged.
    assert target.read_text(encoding="utf-8") == existing


def test_cli_writes_personality_on_success(tmp_path, httpx_mock):
    httpx_mock.add_response(
        url="http://planner.test/v1/chat/completions",
        method="POST",
        json=_planner_response(FAKE_PERSONALITY),
    )

    app = _typer_app()
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "--lat", "37.7749",
            "--lon", "-122.4194",
            "--datetime", "2026-05-05T14:23:00",
            "--tz", "America/Los_Angeles",
            "--data-dir", str(tmp_path),
            "--planner-url", "http://planner.test",
            "--planner-model", "Qwen/Qwen3-14B",
        ],
    )
    assert res.exit_code == 0, res.output
    target = tmp_path / "prompts" / "personality.txt"
    assert target.exists()
    written = target.read_text(encoding="utf-8")
    assert FAKE_PERSONALITY in written
    # Confirmation line printed.
    assert "wrote " in res.output


def test_cli_force_overwrites_existing(tmp_path, httpx_mock):
    httpx_mock.add_response(
        url="http://planner.test/v1/chat/completions",
        method="POST",
        json=_planner_response(FAKE_PERSONALITY),
    )
    target_dir = tmp_path / "prompts"
    target_dir.mkdir(parents=True)
    target = target_dir / "personality.txt"
    target.write_text("stale", encoding="utf-8")

    app = _typer_app()
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "--lat", "37.77",
            "--lon", "-122.42",
            "--datetime", "2026-05-05T14:23:00",
            "--tz", "America/Los_Angeles",
            "--data-dir", str(tmp_path),
            "--planner-url", "http://planner.test",
            "--planner-model", "Qwen/Qwen3-14B",
            "--force",
        ],
    )
    assert res.exit_code == 0, res.output
    assert FAKE_PERSONALITY in target.read_text(encoding="utf-8")
