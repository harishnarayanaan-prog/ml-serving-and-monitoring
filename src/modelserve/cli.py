"""CLI entry point for modelserve."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import uvicorn

from modelserve.data import DriftSpec, generate_dataset
from modelserve.evaluate import run_full_evaluation
from modelserve.loadtest import run_load_test
from modelserve.registry import ModelRegistry
from modelserve.serve import create_app
from modelserve.train import TrainConfig, train_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="modelserve", description="ML serving and monitoring CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a deterministic model")
    p_train.add_argument("--out", default="data/generated/train_out")
    p_train.add_argument("--samples", type=int, default=2000)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--model-type", choices=["logreg", "rf"], default="logreg")

    p_reg = sub.add_parser("register", help="Register a trained model")
    p_reg.add_argument("--registry", default="registry")
    p_reg.add_argument("--version", required=True)
    p_reg.add_argument("--model-dir", required=True)
    p_reg.add_argument("--stage", choices=["staging", "production"], default="staging")

    p_prom = sub.add_parser("promote", help="Promote a model version to production")
    p_prom.add_argument("--registry", default="registry")
    p_prom.add_argument("--version", required=True)

    p_rb = sub.add_parser("rollback", help="Roll back production to previous version")
    p_rb.add_argument("--registry", default="registry")

    p_srv = sub.add_parser("serve", help="Start FastAPI server")
    p_srv.add_argument("--registry", default="registry")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    p_sim = sub.add_parser("simulate", help="Generate synthetic dataset with optional drift")
    p_sim.add_argument("--samples", type=int, default=300)
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--drift", default="no_drift")
    p_sim.add_argument("--magnitude", type=float, default=1.0)
    p_sim.add_argument("--out", default="data/generated/sim.csv")

    p_eval = sub.add_parser("eval", help="Run DEV/TEST drift and canary evaluation")
    p_eval.add_argument("--out", default="data/generated")

    p_lt = sub.add_parser("loadtest", help="Run async httpx load test")
    p_lt.add_argument("--registry", default="registry")
    p_lt.add_argument("--requests", type=int, default=200)
    p_lt.add_argument("--concurrency", type=int, default=10)
    p_lt.add_argument("--url", default="")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        res = train_model(
            Path(args.out),
            TrainConfig(n_samples=args.samples, seed=args.seed, model_type=args.model_type),
        )
        print(
            json.dumps(
                {
                    "metadata_hash": res["metadata"]["metadata_hash"],
                    "metrics": res["metadata"]["metrics"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "register":
        reg = ModelRegistry(Path(args.registry))
        mdir = Path(args.model_dir)
        entry = reg.register(
            args.version,
            mdir / "model.joblib",
            mdir / "metadata.json",
            mdir / "MODEL_CARD.md",
            stage=args.stage,
        )
        print(json.dumps(entry, indent=2))
        return 0

    if args.command == "promote":
        reg = ModelRegistry(Path(args.registry))
        print(json.dumps(reg.promote(args.version), indent=2))
        return 0

    if args.command == "rollback":
        reg = ModelRegistry(Path(args.registry))
        print(json.dumps(reg.rollback(), indent=2))
        return 0

    if args.command == "serve":
        app = create_app(registry_dir=Path(args.registry))
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.command == "simulate":
        df = generate_dataset(
            args.samples,
            seed=args.seed,
            drift=DriftSpec(
                drift_type=args.drift, magnitude=args.magnitude, start_idx=args.samples // 3
            ),
        )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"Wrote {len(df)} rows to {out_path}")
        return 0

    if args.command == "eval":
        report = run_full_evaluation(args.out)
        print(
            json.dumps(
                {
                    "dev_manifest_sha256": report["dev_manifest_sha256"],
                    "test_manifest_sha256": report["test_manifest_sha256"],
                    "selected_params": report["selected_params"],
                    "false_alarm_per_1k": report["test_evaluation"]["false_alarm_per_1k_windows"],
                    "canary": report["canary_simulation"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "loadtest":
        if args.url:
            res = asyncio.run(
                run_load_test(
                    base_url=args.url, n_requests=args.requests, concurrency=args.concurrency
                )
            )
        else:
            app = create_app(registry_dir=Path(args.registry))
            res = asyncio.run(
                run_load_test(app=app, n_requests=args.requests, concurrency=args.concurrency)
            )
        print(json.dumps(res.__dict__, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
