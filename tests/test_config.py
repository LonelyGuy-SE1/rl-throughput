from rl_throughput.config import ENV_PRESETS, BenchConfig


def test_presets_resolve():
    assert BenchConfig().resolve("montezuma") == ENV_PRESETS["montezuma"]
    assert BenchConfig().resolve("humanoid") == "Humanoid-v4"


def test_raw_ids_pass_through():
    assert BenchConfig().resolve("ALE/Pong-v5") == "ALE/Pong-v5"


def test_default_envs_cover_every_preset():
    assert set(BenchConfig().envs) == set(ENV_PRESETS)
