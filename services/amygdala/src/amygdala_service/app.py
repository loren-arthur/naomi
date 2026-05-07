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

import asyncio
import base64
import datetime as _dt
import logging
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from uuid import UUID, uuid4

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

import torch
import torch.nn.functional as F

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
    TrainRequest,
    TrainResponse,
    TrainSample,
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

        # Joint optimizer over trunk + heads. Both are shared across
        # naomis (per-naomi adapters not landed yet); `/v1/train` mutates
        # weights in place so the next readout sees them — the hot-load
        # path. Trunk params join the optimizer when `trunk_lr > 0` and
        # the trunk has trainable parameters (mock trunks return none).
        param_groups = [
            {
                "params": [p for p in heads.parameters() if p.requires_grad],
                "lr": settings.heads_lr,
            },
        ]
        trunk_params = [p for p in trunk.parameters() if p.requires_grad]
        if trunk_params and settings.trunk_lr > 0.0:
            param_groups.append(
                {"params": trunk_params, "lr": settings.trunk_lr}
            )
            logger.info(
                "joint optimizer: %d trunk params at lr=%g + heads at lr=%g",
                sum(p.numel() for p in trunk_params),
                settings.trunk_lr,
                settings.heads_lr,
            )
        else:
            logger.info(
                "heads-only optimizer (trunk frozen): trunk_params=%d trunk_lr=%g",
                len(trunk_params),
                settings.trunk_lr,
            )
        optimizer = torch.optim.Adam(param_groups)

        # If a trunk fine-tune checkpoint exists from a prior session,
        # load it on top of the pretrained weights so training continues
        # where it left off.
        _maybe_load_trunk_checkpoint(settings.checkpoint_dir, trunk)

        app.state.settings = settings
        app.state.trunk = trunk
        app.state.heads = heads
        app.state.sessions = manager
        app.state.rnd_store = rnd_store
        app.state.heads_optimizer = optimizer  # name retained; now joint
        # Serializes /v1/train against /readout so we don't mid-step a
        # forward pass with partially-updated head weights.
        app.state.train_lock = asyncio.Lock()
        # Counter for shrink-and-perturb cadence. Persisted alongside
        # the trunk checkpoint so a restart doesn't reset the schedule.
        app.state.shrink_perturb_counter = _load_shrink_perturb_counter(
            settings.checkpoint_dir
        )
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

        # `state_hash` fingerprints the hidden state for observability —
        # TUI display + checkpoint/restore continuity assertions. Training
        # used to look up cached hidden tensors by this hash; that path is
        # gone, replaced by `/v1/train`'s window-replay forward.
        digest = SessionManager_state_hash(blob)

        return ReadoutResponse(
            valence=bundle.valence,
            arousal=bundle.arousal,
            novelty=bundle.novelty,
            interrupt_strength=bundle.interrupt_strength,
            rnd_loss=bundle.rnd_loss,
            state_hash=digest,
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

    @app.post("/v1/train", response_model=TrainResponse)
    async def train(
        body: TrainRequest,
        x_naomi_id: Optional[str] = Header(default=None, alias="X-Naomi-Id"),
    ) -> TrainResponse:
        """Joint supervised step on the trunk + valence/arousal/interrupt
        heads from reflection-emitted labels.

        Each sample carries an `anchor_event_id` (for correlation) and a
        `window` of rendered events the wake-time amygdala consumed
        immediately before the readout. The service forwards the window
        through the trunk from initial state in training mode, runs the
        head named by `label_kind` on the resulting hidden, and runs
        backward through both the head and the trunk so weights co-adapt.

        Trunk + head weights mutate the in-process modules directly —
        the next readout is the hot-load. Trunk weights are also
        persisted to disk so a service restart resumes from the
        fine-tuned checkpoint, not the pretrained weights.
        """
        naomi_id = _parse_naomi_id(x_naomi_id)
        if not body.samples and not body.replay_samples:
            return TrainResponse(
                samples_received=0,
                samples_trained=0,
                replay_samples_received=0,
                replay_samples_trained=0,
                epochs=0,
                loss_final=0.0,
                replay_loss_final=0.0,
                checkpoint_ref="",
            )

        trunk = app.state.trunk
        heads = app.state.heads
        optimizer = app.state.heads_optimizer
        device = heads.device
        if body.learning_rate is not None:
            for g in optimizer.param_groups:
                g["lr"] = float(body.learning_rate)

        loss_final = 0.0
        replay_loss_final = 0.0
        samples_trained = 0
        replay_trained = 0
        trunk_grad_seen = False
        async with app.state.train_lock:
            trunk.set_train_mode(True)
            try:
                for _epoch in range(int(body.epochs)):
                    # Labeled samples first: head MSE, joint backward
                    # through trunk (when trunk has trainable params).
                    for sample in body.samples:
                        if sample.label_kind == "novelty":
                            # `novelty` labels would train the per-naomi
                            # RND predictor; that's the online wake-time
                            # path (`/v1/consume`), not this endpoint.
                            continue
                        events = [(ev.kind, ev.text) for ev in sample.window]
                        hidden = trunk.forward_window(events).to(device)
                        if hidden.requires_grad:
                            trunk_grad_seen = True

                        optimizer.zero_grad(set_to_none=True)
                        target = torch.tensor(
                            float(sample.label_value),
                            device=device,
                            dtype=torch.float32,
                        )
                        if sample.label_kind == "valence":
                            pred = heads.valence(hidden).reshape(())
                        elif sample.label_kind == "arousal":
                            pred = heads.arousal(hidden).reshape(())
                        elif sample.label_kind == "interrupt_should_have_been":
                            pred = heads.interrupt(hidden).reshape(())
                        else:
                            continue
                        loss = F.mse_loss(pred, target)
                        loss.backward()
                        optimizer.step()
                        loss_final = float(loss.detach().item())
                        samples_trained += 1

                    # Replay samples next: next-token CE through the
                    # trunk. No-op when the trunk has no LM loss
                    # available (mock trunk) or when there are no replay
                    # samples for this cycle.
                    for replay in body.replay_samples:
                        events = [(ev.kind, ev.text) for ev in replay.window]
                        loss = trunk.forward_window_lm_loss(events)
                        if loss is None:
                            continue
                        if loss.requires_grad:
                            trunk_grad_seen = True
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                        replay_loss_final = float(loss.detach().item())
                        replay_trained += 1
            finally:
                trunk.set_train_mode(False)

        # Post-training: trunk weights have changed if trunk_grad_seen.
        # Shrink-and-perturb every Nth swap to combat plasticity loss
        # from repeated single-task fine-tunes. Counter persisted so a
        # restart doesn't reset the cadence.
        shrink_perturb_fired = False
        rnd_reset = 0
        settings = app.state.settings
        if trunk_grad_seen:
            counter = int(app.state.shrink_perturb_counter) + 1
            if (
                settings.shrink_perturb_every_n > 0
                and counter >= settings.shrink_perturb_every_n
            ):
                async with app.state.train_lock:
                    n_perturbed = _shrink_and_perturb(
                        trunk,
                        alpha=settings.shrink_alpha,
                        sigma_mult=settings.perturb_sigma_mult,
                    )
                logger.info(
                    "shrink-and-perturb fired: alpha=%g sigma_mult=%g "
                    "params_perturbed=%d",
                    settings.shrink_alpha,
                    settings.perturb_sigma_mult,
                    n_perturbed,
                )
                shrink_perturb_fired = True
                counter = 0
            app.state.shrink_perturb_counter = counter
            _save_shrink_perturb_counter(settings.checkpoint_dir, counter)

            # Trunk swap → reset every naomi's RND predictor (target
            # frozen) so novelty re-fits to the new feature space.
            rnd_reset = await app.state.rnd_store.reset_predictors_after_trunk_swap()

        heads_ckpt = _save_heads_checkpoint(
            settings.checkpoint_dir, naomi_id, heads
        )
        trunk_ckpt = _maybe_save_trunk_checkpoint(
            settings.checkpoint_dir, trunk
        ) if trunk_grad_seen else None
        ckpt_ref = str(trunk_ckpt) if trunk_ckpt else str(heads_ckpt)
        logger.info(
            "trained naomi=%s labeled=%d/%d replay=%d/%d "
            "head_loss=%.6f replay_loss=%.6f joint=%s "
            "shrink_perturb=%s rnd_reset=%d heads_ckpt=%s trunk_ckpt=%s",
            naomi_id,
            samples_trained,
            len(body.samples),
            replay_trained,
            len(body.replay_samples),
            loss_final,
            replay_loss_final,
            trunk_grad_seen,
            shrink_perturb_fired,
            rnd_reset,
            heads_ckpt,
            trunk_ckpt,
        )
        return TrainResponse(
            samples_received=len(body.samples),
            samples_trained=samples_trained,
            replay_samples_received=len(body.replay_samples),
            replay_samples_trained=replay_trained,
            epochs=int(body.epochs),
            loss_final=loss_final,
            replay_loss_final=replay_loss_final,
            checkpoint_ref=ckpt_ref,
            trunk_swapped=trunk_grad_seen,
            shrink_perturb_fired=shrink_perturb_fired,
            rnd_predictors_reset=rnd_reset,
        )

    return app


_TRUNK_CKPT_NAME = "trunk_state.pt"
_SHRINK_PERTURB_COUNTER_NAME = "shrink_perturb_counter.txt"


def _load_shrink_perturb_counter(base: Path) -> int:
    """Read the shrink-and-perturb cadence counter from disk, or 0 if
    no counter file exists yet."""
    path = base / _SHRINK_PERTURB_COUNTER_NAME
    if not path.exists():
        return 0
    try:
        return int(path.read_text().strip() or "0")
    except (ValueError, OSError):
        return 0


def _save_shrink_perturb_counter(base: Path, value: int) -> None:
    base.mkdir(parents=True, exist_ok=True)
    (base / _SHRINK_PERTURB_COUNTER_NAME).write_text(str(int(value)))


def _shrink_and_perturb(
    trunk: Trunk, alpha: float, sigma_mult: float
) -> int:
    """Scale every trainable trunk parameter by `alpha` (< 1) and add
    Gaussian noise of magnitude `sigma_mult * per_param_std`. Combats
    plasticity loss from repeated single-task fine-tunes — the trunk
    drifts back toward its pre-trained prior while gaining a small
    random kick that can re-open dimensions the optimizer had collapsed.

    Returns the number of parameters perturbed.
    """
    perturbed = 0
    with torch.no_grad():
        for p in trunk.parameters():
            if not p.requires_grad:
                continue
            std = float(p.detach().float().std().item())
            if std <= 0.0 or not math.isfinite(std):
                # Skip empty / degenerate tensors (e.g. unused buffers
                # registered as Parameters by HF wrappers).
                continue
            noise = torch.randn_like(p) * (sigma_mult * std)
            p.mul_(alpha).add_(noise.to(p.dtype))
            perturbed += 1
    return perturbed


def _maybe_save_trunk_checkpoint(base: Path, trunk: Trunk) -> Optional[Path]:
    """Persist the trunk's `state_dict` for restart recovery.

    Trunk weights are shared across naomis (no per-naomi adapters yet),
    so the checkpoint lives at the top of the configured checkpoint dir
    rather than under a `<naomi>/` subdir. Atomic write via tmp+rename
    to avoid a partial file on crash.
    """
    state = _trunk_state_dict(trunk)
    if state is None:
        return None
    base.mkdir(parents=True, exist_ok=True)
    final = base / _TRUNK_CKPT_NAME
    tmp = base / (_TRUNK_CKPT_NAME + ".tmp")
    torch.save(state, tmp)
    tmp.replace(final)
    return final


def _maybe_load_trunk_checkpoint(base: Path, trunk: Trunk) -> None:
    """Load a previously-saved trunk `state_dict` into `trunk` if present.

    Silently no-ops when no checkpoint exists (first boot) or when the
    trunk has no `nn.Module` to load into (mock trunk)."""
    path = base / _TRUNK_CKPT_NAME
    if not path.exists():
        return
    model = getattr(trunk, "model", None)
    if model is None:
        return
    state = torch.load(path, map_location=trunk.device, weights_only=True)
    model.load_state_dict(state)
    logger.info("loaded trunk checkpoint from %s", path)


def _trunk_state_dict(trunk: Trunk) -> Optional[dict]:
    model = getattr(trunk, "model", None)
    if model is None:
        return None
    return model.state_dict()


def _save_heads_checkpoint(base: Path, naomi_id: UUID, heads: HeadBundle) -> Path:
    """Persist current head weights under `<base>/<naomi>/heads/<ts>.pt`.

    On-disk copy is for restart recovery; in-process weights are already
    hot — the next readout uses them.
    """
    now = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = base / str(naomi_id) / "heads"
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / f"{now}.pt"
    torch.save(heads.state_dict(), ckpt)
    return ckpt


def _checkpoint_path(
    base: Path, naomi_id: UUID, session_id: UUID, digest: str
) -> Path:
    return base / str(naomi_id) / str(session_id) / f"{digest}.bin"


def SessionManager_state_hash(blob: bytes) -> str:
    # Standalone re-export so app.py doesn't have to import the static method.
    from .sessions import SessionManager
    return SessionManager.state_hash(blob)
