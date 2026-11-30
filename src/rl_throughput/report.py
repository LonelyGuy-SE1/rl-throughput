from .bench import Measurement
from .stats import relative

HEADER = "| backend | family | steps/s | std | relative |"
RULE = "| --- | --- | --- | --- | --- |"


def env_table(measurements: list[Measurement]) -> str:
    ok = [m for m in measurements if m.status == "ok"]
    rel = relative({m.backend: m.mean for m in ok})
    rows = [HEADER, RULE]
    for m in sorted(ok, key=lambda m: -m.mean):
        rows.append(
            f"| {m.backend} | {m.family} | {m.mean:,.0f} | {m.std:,.0f} | {rel[m.backend]:.2f}x |"
        )
    for m in measurements:
        if m.status != "ok":
            rows.append(f"| {m.backend} | {m.family} | 0 | 0 | {m.error} |")
    return "\n".join(rows)


def matrix(by_env: dict[str, list[Measurement]]) -> str:
    envs = list(by_env)
    names = sorted({m.backend for rows in by_env.values() for m in rows})
    header = "| backend | " + " | ".join(envs) + " |"
    rule = "| --- | " + " | ".join("---" for _ in envs) + " |"
    rows = [header, rule]
    for name in names:
        cells = []
        for env in envs:
            best = max(
                (m.mean for m in by_env[env] if m.status == "ok"), default=0.0
            )
            found = next(
                (m for m in by_env[env] if m.backend == name and m.status == "ok"), None
            )
            cells.append(f"{found.mean / best:.2f}x" if found and best else "n/a")
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def scaling_table(by_count: dict[int, list[Measurement]]) -> str:
    counts = sorted(by_count)
    names = sorted({m.backend for rows in by_count.values() for m in rows})
    header = "| backend | " + " | ".join(str(count) for count in counts) + " |"
    rule = "| --- | " + " | ".join("---" for _ in counts) + " |"
    rows = [header, rule]
    for name in names:
        cells = []
        for count in counts:
            found = next(
                (m for m in by_count[count] if m.backend == name and m.status == "ok"),
                None,
            )
            cells.append(f"{found.mean:,.0f}" if found else "n/a")
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def render(payload: dict) -> str:
    meta = payload["meta"]
    by_env = {
        env: [Measurement(**row) for row in rows]
        for env, rows in payload["envs"].items()
    }
    parts = [
        "# RL environment throughput index",
        "",
        f"{meta['num_envs']} parallel environments, {meta['repeats']} timed windows of "
        f"{meta['seconds']:g}s per backend after a {meta['warmup']:g}s warmup.",
        "",
        "## Versions",
        "",
        "| package | version |",
        "| --- | --- |",
    ]
    for name, version in meta["versions"].items():
        parts.append(f"| {name} | {version} |")
    parts.append("")
    for env, measurements in by_env.items():
        parts.extend([f"## {env}", "", env_table(measurements), ""])
    parts.extend(
        [
            "## Relative throughput",
            "",
            matrix(by_env),
            "",
            "Best in each column is 1.00x.",
        ]
    )
    for env, by_count in payload.get("scaling", {}).items():
        counts = {
            int(count): [Measurement(**row) for row in rows]
            for count, rows in by_count.items()
        }
        parts.extend(
            [
                "",
                f"## Throughput scaling on {env}",
                "",
                scaling_table(counts),
                "",
                "Environment steps per second at increasing parallelism.",
            ]
        )
    return "\n".join(parts)
