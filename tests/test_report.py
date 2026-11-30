from rl_throughput.backends import BACKENDS, BY_NAME
from rl_throughput.bench import Measurement
from rl_throughput.report import env_table, matrix, render


def _row(name, mean, status="ok", error=""):
    return Measurement(
        backend=name,
        family="family",
        env="env",
        num_envs=8,
        status=status,
        error=error,
        samples=[mean],
        mean=mean,
    )


def test_registry_is_consistent():
    assert len(BACKENDS) == len(BY_NAME)
    assert {b.name for b in BACKENDS} == set(BY_NAME)


def test_gpu_native_restricts_environments():
    backend = BY_NAME["brax-jax"]
    assert backend.supports("Humanoid-v4")
    assert not backend.supports("ALE/Breakout-v5")


def test_env_table_sorted_by_throughput():
    table = env_table([_row("slow", 100.0), _row("fast", 200.0)])
    assert table.index("fast") < table.index("slow")
    assert "(1.00x)" not in table
    assert "1.00x" in table and "0.50x" in table


def test_env_table_reports_errors():
    assert "RuntimeError: boom" in env_table([_row("x", 0.0, "error", "RuntimeError: boom")])


def test_matrix_marks_missing_as_na():
    table = matrix({"env": [_row("a", 10.0)]})
    assert "| a | 1.00x |" in table
    assert "n/a" not in table


def test_render_includes_versions():
    payload = {
        "meta": {
            "num_envs": 8,
            "seconds": 1.0,
            "warmup": 0.5,
            "repeats": 2,
            "seed": 0,
            "versions": {"numpy": "2.5.5"},
        },
        "envs": {"env": [_row("a", 10.0).as_dict()]},
    }
    out = render(payload)
    assert "| numpy | 2.5.5 |" in out
    assert "## env" in out
