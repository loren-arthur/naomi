"""FastAPI application factory.

Endpoints (all expect `X-Naomi-Id: <uuid>` header):

* POST   /v1/sessions/open
* POST   /v1/sessions/{session_id}/restore
* POST   /v1/sessions/{session_id}/consume
* POST   /v1/sessions/{session_id}/readout
* POST   /v1/sessions/{session_id}/checkpoint
* POST   /v1/sessions/{session_id}/close
* GET    /healthz
"""

from __future__ import annotations

import base64
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from uuid import UUID, uuid4

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

import torch

from .config import Settings
from .heads import HeadBundle
from .rnd_store import RndStore
from .schemas import (
    CheckpointResponse,
    CloseResponse,
    ConsumeRequest,
    ConsumeResponse,
    ErrorResponse,
    OpenSessionRequest,
    OpenSessionResponse,
    ReadoutRequest,
    ReadoutResponse,
    RestoreSessionRequest,
    RestoreSessionResponse,
)
from .sessions import SessionManager
from .trunk import Trunk, load_trunk, render_event

logger = logging.getLogger(__name__)


def _parse_naomi_id(x_naomi_id: Optional[str]) -> UUID:
    if not x_naomi_id:
        raise HTTPException(status_code=400, detail="missing X-Naomi-Id header")
    try:
        return UUID(x_naomi_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"bad X-Naomi-Id: {e}")


def _parse_session_id(raw: str) -> UUID:
    try:
        return UUID(raw)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"bad session_id: {e}")


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        trunk: Trunk = load_trunk(
            use_mock=settings.use_mock_trunk,
            repo_id=settings.trunk_repo,
            hidden_dim=settings.hidden_dim,
            device=settings.device,
        )
        heads = HeadBundle(hidden_dim=trunk.hidden_dim, device=settings.device)
        manager = SessionManager(trunk)
        rnd_store = RndStore(
            hidden_dim=trunk.hidden_dim,
            device=settings.device,
            lr=settings.rnd_lr,
        )
        settings.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        app.state.settings = settings
        app.state.trunk = trunk
        app.state.heads = heads
        app.state.sessions = manager
        app.state.rnd_store = rnd_store
        yield

    app = FastAPI(
        title="naomi-amygdala",
        version="0.1.0",
        description="Streaming SSM trunk + valence/arousal/novelty heads.",
        lifespan=lifespan,
    )

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
        body = ErrorResponse(error=exc.detail or "error").model_dump()
        return JSONResponse(status_code=exc.status_code, content=body)

    @app.get("/healthz")
    async def healthz() -> dict:
        ready = hasattr(app.state, "trunk")
        return {
            "status": "ok" if ready else "starting",
            "mock_trunk": settings.use_mock_trunk,
            "hidden_dim": getattr(getattr(app.state, "trunk", None), "hidden_dim", None),
        }

    @app.post("/v1/sessions/open", response_model=OpenSessionResponse)
    async def open_session(
        _body: OpenSessionRequest,
        x_naomi_id: Optional[str] = Header(default=None, alias="X-Naomi-Id"),
    ) -> OpenSessionResponse:
        naomi_id = _parse_naomi_id(x_naomi_id)
        session_id = uuid4()
        await app.state.sessions.open(naomi_id, session_id)
        return OpenSessionResponse(session_id=session_id)

    @app.post(
        "/v1/sessions/{session_id}/restore",
        response_model=RestoreSessionResponse,
    )
    async def restore_session(
        session_id: str,
        body: RestoreSessionRequest,
        x_naomi_id: Optional[str] = Header(default=None, alias="X-Naomi-Id"),
    ) -> RestoreSessionResponse:
        naomi_id = _parse_naomi_id(x_naomi_id)
        sid = _parse_session_id(session_id)
        try:
            blob = base64.b64decode(body.blob_b64)
        except Exception as e:
            raise HTTPException(400, f"bad blob_b64: {e}")
        _session, rnd_blob = await app.state.sessions.restore(naomi_id, sid, blob)
        if rnd_blob:
            await app.state.rnd_store.restore(naomi_id, rnd_blob)
        return RestoreSessionResponse(session_id=sid)

    @app.post(
        "/v1/sessions/{session_id}/consume",
        response_model=ConsumeResponse,
    )
    async def consume(
        session_id: str,
        body: ConsumeRequest,
        x_naomi_id: Optional[str] = Header(default=None, alias="X-Naomi-Id"),
    ) -> ConsumeResponse:
        naomi_id = _parse_naomi_id(x_naomi_id)
        sid = _parse_session_id(session_id)
        session = app.state.sessions.get(naomi_id, sid)
        if session is None:
            raise HTTPException(404, f"session not found: {sid}")

        async with session.lock:
            state = session.state
            for ev in body.events:
                rendered = render_event(ev.kind, ev.text)
                state = app.state.trunk.step(state, rendered)
            session.state = state
            hidden = app.state.trunk.hidden(state)

        # Online RND update on the post-consume hidden state. Per-naomi
        # scope: same naomi pools experience across sessions; predictor
        # weights live in `app.state.rnd_store` keyed by naomi_id.
        # Order is *report-then-train*: observe surprise, fold it into
        # running stats, then take the optimizer step. So the next
        # readout reflects this batch's surprise before the predictor
        # has adapted to it.
        if body.events:
            naomi_rnd = await app.state.rnd_store.get_or_create(naomi_id)
            async with naomi_rnd.lock:
                # Clone+detach defensively in case the trunk returned an
                # autograd-poisoned tensor (e.g. inference-mode flag, an
                # earlier graph). The RND predictor needs a clean leaf.
                h = hidden.detach().clone().to(
                    naomi_rnd.rnd.target[0].weight.device
                )
                rnd_out = naomi_rnd.rnd(h)
                # Update running stats with the *current* surprise; this
                # is the novelty signal for the events just consumed.
                naomi_rnd.rnd.update_stats(rnd_out.raw_loss)
                if app.state.settings.rnd_train:
                    naomi_rnd.optimizer.zero_grad(set_to_none=True)
                    rnd_out.loss.backward()
                    naomi_rnd.optimizer.step()
        return ConsumeResponse(consumed=len(body.events))

    @app.post(
        "/v1/sessions/{session_id}/readout",
        response_model=ReadoutResponse,
    )
    async def readout(
        session_id: str,
        body: ReadoutRequest,
        x_naomi_id: Optional[str] = Header(default=None, alias="X-Naomi-Id"),
    ) -> ReadoutResponse:
        naomi_id = _parse_naomi_id(x_naomi_id)
        sid = _parse_session_id(session_id)
        session = app.state.sessions.get(naomi_id, sid)
        if session is None:
            raise HTTPException(404, f"session not found: {sid}")

        # Both Input and Candidate readouts run on the *current* state without
        # mutating it. Candidate readouts represent hypothetical continuations;
        # the trait callers feed candidate text via `consume` only when they
        # decide to commit to it. (See docs/wake/amygdala.md.)
        # Use this naomi's RND if it exists; otherwise fall back to the
        # bundle's default (a fresh predictor, never trained). A naomi
        # gets her own RND on her first consume, so a readout-before-
        # consume on a brand-new session uses the bundle default — fine
        # for this case since there's nothing to be surprised by yet.
        naomi_rnd_entry = app.state.rnd_store.get(naomi_id)
        rnd_module = (
            naomi_rnd_entry.rnd if naomi_rnd_entry is not None else app.state.heads.rnd
        )

        async with session.lock:
            hidden = app.state.trunk.hidden(session.state)
            with torch.no_grad():
                bundle = app.state.heads.readout(
                    hidden,
                    rnd=rnd_module,
                    w_valence=app.state.settings.w_valence,
                    w_arousal=app.state.settings.w_arousal,
                    w_novelty=app.state.settings.w_novelty,
                )
            blob = app.state.sessions.serialize_state(session.state)

        return ReadoutResponse(
            valence=bundle.valence,
            arousal=bundle.arousal,
            novelty=bundle.novelty,
            interrupt_strength=bundle.interrupt_strength,
            rnd_loss=bundle.rnd_loss,
            state_hash=SessionManager_state_hash(blob),
        )

    @app.post(
        "/v1/sessions/{session_id}/checkpoint",
        response_model=CheckpointResponse,
    )
    async def checkpoint(
        session_id: str,
        x_naomi_id: Optional[str] = Header(default=None, alias="X-Naomi-Id"),
    ) -> CheckpointResponse:
        naomi_id = _parse_naomi_id(x_naomi_id)
        sid = _parse_session_id(session_id)
        session = app.state.sessions.get(naomi_id, sid)
        if session is None:
            raise HTTPException(404, f"session not found: {sid}")

        async with session.lock:
            trunk_blob = app.state.sessions.serialize_state(session.state)

        # `state_hash` is a fingerprint of the trunk hidden state alone —
        # matches what `readout` returns, and what callers compare against.
        # The persisted blob also carries the per-naomi RND state so a
        # restore resumes training coherently.
        digest = SessionManager_state_hash(trunk_blob)
        rnd_blob = app.state.rnd_store.serialize(naomi_id)
        bundle_blob = app.state.sessions.serialize_bundle(session.state, rnd_blob)

        ckpt_path = _checkpoint_path(
            app.state.settings.checkpoint_dir, naomi_id, sid, digest
        )
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_path.write_bytes(bundle_blob)
        return CheckpointResponse(
            blob_b64=base64.b64encode(bundle_blob).decode("ascii"),
            blob_ref=str(ckpt_path),
            state_hash=digest,
        )

    @app.post(
        "/v1/sessions/{session_id}/close",
        response_model=CloseResponse,
    )
    async def close(
        session_id: str,
        x_naomi_id: Optional[str] = Header(default=None, alias="X-Naomi-Id"),
    ) -> CloseResponse:
        naomi_id = _parse_naomi_id(x_naomi_id)
        sid = _parse_session_id(session_id)
        ok = await app.state.sessions.close(naomi_id, sid)
        return CloseResponse(closed=ok)

    return app


def _checkpoint_path(
    base: Path, naomi_id: UUID, session_id: UUID, digest: str
) -> Path:
    return base / str(naomi_id) / str(session_id) / f"{digest}.bin"


def SessionManager_state_hash(blob: bytes) -> str:
    # Standalone re-export so app.py doesn't have to import the static method.
    from .sessions import SessionManager
    return SessionManager.state_hash(blob)
