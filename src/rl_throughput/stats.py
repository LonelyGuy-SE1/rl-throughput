import statistics


def summarize(samples: list[float]) -> dict:
    return {
        "mean": statistics.fmean(samples),
        "std": statistics.pstdev(samples) if len(samples) > 1 else 0.0,
        "median": statistics.median(samples),
        "minimum": min(samples),
        "maximum": max(samples),
    }


def relative(values: dict[str, float]) -> dict[str, float]:
    best = max(values.values(), default=0.0)
    if not best:
        return {key: 0.0 for key in values}
    return {key: value / best for key, value in values.items()}
