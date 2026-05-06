"""`naomi-trainer` CLI.

Subcommands:

    naomi-trainer prepare-dpo --trace-dir … --out …
    naomi-trainer prepare-amygdala --trace-dir … --out …
    naomi-trainer train --component {planner_dpo,amygdala_heads} \\
                       --trace-dir … --naomi-id … --sleep-cycle-id … \\
                       --mode {mock,unsloth} [--base-model …]

`train` is the entrypoint the orchestrator's sleep cycle invokes. It
prints a single JSON object on stdout describing the produced
checkpoint dir; the orchestrator parses that and stamps the
`TrainingRun.checkpoint_after` field.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from naomi_trainer.dataset import (
    build_amygdala_dataset,
    build_dpo_dataset,
    write_jsonl,
)


def _add_prepare_dpo(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "prepare-dpo", help="Build a DPO JSONL dataset from PlannerPreference events."
    )
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_cmd_prepare_dpo)


def _add_prepare_amygdala(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "prepare-amygdala",
        help="Build an amygdala-heads JSONL dataset from OutcomeLabel events.",
    )
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_cmd_prepare_amygdala)


def _add_train(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("train", help="Run a training job.")
    p.add_argument(
        "--component",
        choices=["planner_dpo", "amygdala_heads"],
        required=True,
    )
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--naomi-id", required=True)
    p.add_argument("--sleep-cycle-id", required=True)
    p.add_argument(
        "--mode",
        choices=["mock", "unsloth"],
        default="mock",
        help="`mock` writes a placeholder checkpoint dir for plumbing tests; "
        "`unsloth` runs the real fine-tune (requires the unsloth extras).",
    )
    p.add_argument(
        "--base-model",
        default=None,
        help="Override the default base model for the component.",
    )
    p.set_defaults(func=_cmd_train)


def _cmd_prepare_dpo(args: argparse.Namespace) -> int:
    samples = build_dpo_dataset(args.trace_dir)
    n = write_jsonl(samples, args.out)
    print(json.dumps({"out": str(args.out), "samples": n}))
    return 0


def _cmd_prepare_amygdala(args: argparse.Namespace) -> int:
    samples = build_amygdala_dataset(args.trace_dir)
    n = write_jsonl(samples, args.out)
    print(json.dumps({"out": str(args.out), "samples": n}))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    if args.component == "planner_dpo":
        samples = build_dpo_dataset(args.trace_dir)
        if args.mode == "mock":
            from naomi_trainer.mock_trainer import train_dpo_mock

            result = train_dpo_mock(
                args.trace_dir,
                args.naomi_id,
                args.sleep_cycle_id,
                samples,
                base_model=args.base_model or "Qwen/Qwen3-14B",
            )
        else:
            from naomi_trainer.unsloth_trainer import train_dpo_unsloth

            result = train_dpo_unsloth(
                args.trace_dir,
                args.naomi_id,
                args.sleep_cycle_id,
                samples,
                base_model=args.base_model or "Qwen/Qwen3-14B",
            )
    else:  # amygdala_heads
        samples = build_amygdala_dataset(args.trace_dir)
        if args.mode == "mock":
            from naomi_trainer.mock_trainer import train_amygdala_mock

            result = train_amygdala_mock(
                args.trace_dir,
                args.naomi_id,
                args.sleep_cycle_id,
                samples,
                base_model=args.base_model or "RWKV/RWKV7-Goose-World2.9-0.4B-HF",
            )
        else:
            from naomi_trainer.unsloth_trainer import train_amygdala_unsloth

            result = train_amygdala_unsloth(
                args.trace_dir,
                args.naomi_id,
                args.sleep_cycle_id,
                samples,
                base_model=args.base_model or "RWKV/RWKV7-Goose-World2.9-0.4B-HF",
            )

    print(json.dumps(result))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="naomi-trainer")
    sub = parser.add_subparsers(dest="cmd", required=True)
    _add_prepare_dpo(sub)
    _add_prepare_amygdala(sub)
    _add_train(sub)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
