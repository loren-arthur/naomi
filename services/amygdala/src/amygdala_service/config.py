"""Service configuration. Sourced from env + CLI flags."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


# Default to RWKV-7 World 0.4B. The 0.19B variant referenced in the design
# doc is not published as a polished HF release; the smallest first-class
# RWKV-7 World model on HF is 0.4B. Picked deliberately.
# Verified canonical HF id: `RWKV/RWKV7-Goose-World2.9-0.4B-HF`. World3
# variants exist at 1.5B and 2.9B but not at 0.4B as of the model lookup.
DEFAULT_TRUNK_REPO = "RWKV/RWKV7-Goose-World2.9-0.4B-HF"
DEFAULT_HIDDEN_DIM = 768  # RWKV-7-0.4B has hidden_size=768.
DEFAULT_PORT = 8081


@dataclass
class Settings:
    use_mock_trunk: bool
    trunk_repo: str
    # Hidden dim used by mock trunk and the heads. Real-trunk path discovers
    # this from the loaded model and overrides at startup.
    hidden_dim: int
    checkpoint_dir: Path
    device: str
    port: int
    host: str

    # Interrupt-strength linear-combo weights (see docs/wake/amygdala.md).
    w_valence: float
    w_arousal: float
    w_novelty: float

    # RND online-training knobs.
    rnd_train: bool
    rnd_lr: float

    # Sleep-time supervised training of valence/arousal/interrupt heads.
    # Heads are random-init at first wake and stay shape-correct only;
    # `/v1/train` runs Adam steps against reflection-emitted labels.
    heads_lr: float
    # Sleep-time fine-tune of the trunk itself. Joint backward through
    # the trunk + heads on each labeled training sample. Set to 0.0 to
    # freeze the trunk and train heads only (the pre-joint behavior).
    # Smaller than `heads_lr` because the trunk has 6+ orders of
    # magnitude more parameters than the heads.
    trunk_lr: float
    # Shrink-and-perturb cadence: every N successful trunk-train cycles,
    # scale all trunk params by `shrink_alpha` and add Gaussian noise
    # scaled by `perturb_sigma_mult * per_param_std`. Combats plasticity
    # loss / drift collapse from repeated single-task fine-tunes. 0 to
    # disable. Conservative defaults — there's no eval gate, so violent
    # perturbations would degrade Naomi visibly between cycles.
    shrink_perturb_every_n: int
    shrink_alpha: float
    perturb_sigma_mult: float

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            use_mock_trunk=_env_bool("NAOMI_AMYG_MOCK_TRUNK", False),
            trunk_repo=os.environ.get("NAOMI_AMYG_TRUNK_REPO", DEFAULT_TRUNK_REPO),
            hidden_dim=int(os.environ.get("NAOMI_AMYG_HIDDEN_DIM", DEFAULT_HIDDEN_DIM)),
            checkpoint_dir=Path(
                os.environ.get(
                    "NAOMI_AMYG_CHECKPOINT_DIR",
                    str(Path.home() / ".naomi" / "amygdala" / "checkpoints"),
                )
            ),
            device=os.environ.get("NAOMI_AMYG_DEVICE", "cpu"),
            port=int(os.environ.get("NAOMI_AMYG_PORT", DEFAULT_PORT)),
            host=os.environ.get("NAOMI_AMYG_HOST", "127.0.0.1"),
            w_valence=float(os.environ.get("NAOMI_AMYG_W_VALENCE", "0.5")),
            w_arousal=float(os.environ.get("NAOMI_AMYG_W_AROUSAL", "0.3")),
            w_novelty=float(os.environ.get("NAOMI_AMYG_W_NOVELTY", "0.2")),
            rnd_train=_env_bool("NAOMI_AMYG_RND_TRAIN", True),
            rnd_lr=float(os.environ.get("NAOMI_AMYG_RND_LR", "1e-4")),
            heads_lr=float(os.environ.get("NAOMI_AMYG_HEADS_LR", "1e-3")),
            trunk_lr=float(os.environ.get("NAOMI_AMYG_TRUNK_LR", "1e-5")),
            shrink_perturb_every_n=int(
                os.environ.get("NAOMI_AMYG_SHRINK_PERTURB_EVERY_N", "10")
            ),
            shrink_alpha=float(os.environ.get("NAOMI_AMYG_SHRINK_ALPHA", "0.95")),
            perturb_sigma_mult=float(
                os.environ.get("NAOMI_AMYG_PERTURB_SIGMA_MULT", "0.001")
            ),
        )


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}
