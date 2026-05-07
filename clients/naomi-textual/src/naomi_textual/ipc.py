"""IPC client for the Naomi daemon over a Unix domain socket.

The daemon exposes:
  - GET /healthz       -> "ok"
  - GET /events?follow=true  -> Server-Sent Events stream of trace events
  - POST /input        -> body {"text": "..."}, returns 202 "queued"

Each SSE `data:` frame is a single JSON object matching `naomi_trace::Event`.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
from httpx_sse import aconnect_sse

log = logging.getLogger(__name__)


class NaomiIpcClient:
    """Async client that talks HTTP-over-UDS to the Naomi daemon."""

    def __init__(self, socket_path: str | Path) -> None:
        self.socket_path = str(socket_path)
        # Bare hostname is fine — UDS transport ignores it. We pick "naomid"
        # so log lines are recognizable.
        self._base_url = "http://naomid"
        self._transport = httpx.AsyncHTTPTransport(uds=self.socket_path)
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "NaomiIpcClient":
        self._client = httpx.AsyncClient(
            transport=self._transport,
            base_url=self._base_url,
            timeout=httpx.Timeout(10.0, read=None),
        )
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                transport=self._transport,
                base_url=self._base_url,
                timeout=httpx.Timeout(10.0, read=None),
            )
        return self._client

    async def healthz(self) -> str:
        client = self._ensure_client()
        resp = await client.get("/healthz")
        resp.raise_for_status()
        return resp.text

    async def submit_input(self, text: str) -> bool:
        """POST /input. Returns True on 202 ACCEPTED."""
        client = self._ensure_client()
        resp = await client.post("/input", json={"text": text})
        if resp.status_code == 202:
            return True
        log.warning("submit_input: unexpected status %s body=%r", resp.status_code, resp.text)
        return False

    async def stream_events(
        self,
        *,
        reconnect: bool = True,
        backoff_initial: float = 0.5,
        backoff_max: float = 10.0,
        backfill: int = 0,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield decoded events from `/events?follow=true`.

        Reconnects on transport errors with exponential backoff when
        `reconnect` is True. Each yielded value is the JSON-decoded event
        dict (matches `naomi_trace::Event`).

        When `backfill > 0`, the daemon replays the last N events from the
        on-disk trace before live streaming begins. Backfill is requested
        on every (re)connect so a dropped stream rehydrates state on
        return — `AppState` dedupes by `event_id` to suppress overlap.
        """
        backoff = backoff_initial
        while True:
            client = self._ensure_client()
            params: dict[str, str] = {"follow": "true"}
            if backfill > 0:
                params["backfill"] = str(backfill)
            try:
                async with aconnect_sse(
                    client, "GET", "/events", params=params
                ) as event_source:
                    backoff = backoff_initial
                    async for sse in event_source.aiter_sse():
                        if not sse.data:
                            continue
                        try:
                            yield json.loads(sse.data)
                        except json.JSONDecodeError as e:
                            log.warning("decode error: %s data=%r", e, sse.data[:200])
            except (httpx.HTTPError, OSError, ConnectionError) as e:
                if not reconnect:
                    raise
                log.warning("event stream broken: %s; retrying in %.1fs", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, backoff_max)
            else:
                if not reconnect:
                    return
                # Server closed cleanly; pause briefly then reconnect.
                await asyncio.sleep(backoff_initial)


async def _smoke(socket_path: str, n: int = 5) -> None:
    """Standalone smoke-test entrypoint: connect and print N events."""
    async with NaomiIpcClient(socket_path) as ipc:
        print("healthz:", await ipc.healthz())
        i = 0
        async for ev in ipc.stream_events(reconnect=False):
            print(json.dumps(ev)[:300])
            i += 1
            if i >= n:
                break


if __name__ == "__main__":
    import sys

    sock = sys.argv[1] if len(sys.argv) > 1 else "naomi-data/naomid.sock"
    asyncio.run(_smoke(sock))
