import argparse
import csv
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

from dataclasses import replace

from .backends import BACKENDS, BY_NAME
from .bench import measure
from .config import (
    ENV_PRESETS,
    SCALING_BACKENDS,
    SCALING_COUNTS,
    SCALING_ENV,
    BenchConfig,
)
from .report import render

DISTRIBUTIONS = (
    "numpy",
    "gymnasium",
    "ale-py",
    "stable-baselines3",
    "pufferlib",
    "envpool",
    "torch",
    "jax",
    "brax",
    "gym-anytrading",
    "gym-trading-env",
)


def versions() -> dict:
    found = {}
    for name in DISTRIBUTIONS:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = "unavailable"
    return found


def run_env(preset: str, cfg: BenchConfig) -> dict:
    env_id = cfg.resolve(preset)
    names = cfg.backends or tuple(backend.name for backend in BACKENDS)
    measurements = []
    for name in names:
        backend = BY_NAME[name]
        if not backend.supports(env_id):
            continue
        measurements.append(measure(backend, env_id, cfg).as_dict())
    return {"preset": preset, "env": env_id, "measurements": measurements}


def run_scaling(cfg: BenchConfig, count: int, env_id: str) -> dict:
    scaled = replace(cfg, num_envs=count)
    measurements = []
    for name in SCALING_BACKENDS:
        backend = BY_NAME[name]
        if not backend.supports(env_id):
            continue
        measurements.append(measure(backend, env_id, scaled).as_dict())
    return {"env": env_id, "count": count, "measurements": measurements}


def build_payload(cfg: BenchConfig, results: list[dict], scaling: list[dict]) -> dict:
    by_count: dict[str, dict[int, list]] = {}
    for item in scaling:
        by_count.setdefault(item["env"], {})[item["count"]] = item["measurements"]
    payload = {
        "meta": {
            "num_envs": cfg.num_envs,
            "seconds": cfg.seconds,
            "warmup": cfg.warmup,
            "repeats": cfg.repeats,
            "seed": cfg.seed,
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "versions": versions(),
        },
        "envs": {result["env"]: result["measurements"] for result in results},
        "scaling": by_count,
    }
    payload["markdown"] = render(payload)
    return payload


def run(cfg: BenchConfig) -> dict:
    return build_payload(
        cfg,
        [run_env(preset, cfg) for preset in cfg.envs],
        [run_scaling(cfg, count, SCALING_ENV) for count in SCALING_COUNTS],
    )


def write(payload: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(payload, indent=2))
    (out / "summary.md").write_text(payload["markdown"] + "\n")
    rows = [row for rows in payload["envs"].values() for row in rows]
    if rows:
        with (out / "results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rl-throughput")
    parser.add_argument("--envs", nargs="*", default=list(ENV_PRESETS))
    parser.add_argument("--backends", nargs="*", default=[])
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--warmup", type=float, default=1.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = BenchConfig(
        envs=tuple(args.envs),
        backends=tuple(args.backends),
        num_envs=args.num_envs,
        seconds=args.seconds,
        warmup=args.warmup,
        repeats=args.repeats,
        seed=args.seed,
    )
    payload = run(cfg)
    write(payload, args.out)
    print(payload["markdown"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
