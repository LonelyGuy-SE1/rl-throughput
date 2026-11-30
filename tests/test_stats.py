from rl_throughput.stats import relative, summarize


def test_summarize():
    out = summarize([10.0, 20.0, 30.0])
    assert out["mean"] == 20.0
    assert out["median"] == 20.0
    assert out["minimum"] == 10.0
    assert out["maximum"] == 30.0
    assert out["std"] > 0


def test_summarize_single_sample():
    out = summarize([5.0])
    assert out["mean"] == 5.0
    assert out["std"] == 0.0


def test_relative_normalizes_to_best():
    out = relative({"a": 100.0, "b": 50.0})
    assert out["a"] == 1.0
    assert out["b"] == 0.5


def test_relative_handles_zeros():
    assert relative({"a": 0.0}) == {"a": 0.0}
