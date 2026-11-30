from rl_throughput.bench import Measurement
from rl_throughput.report import scaling_table


def _row(name, mean, status="ok"):
    return Measurement(
        backend=name, family="family", env="env", num_envs=8, status=status, mean=mean
    )


def test_scaling_table_orders_counts():
    table = scaling_table({32: [_row("a", 10.0)], 2048: [_row("a", 99.0)]})
    assert table.splitlines()[0] == "| backend | 32 | 2048 |"
    assert "| a | 10 | 99 |" in table


def test_scaling_table_marks_missing():
    table = scaling_table({32: [_row("a", 10.0), _row("b", 0.0, "error")]})
    assert "| b | n/a |" in table
