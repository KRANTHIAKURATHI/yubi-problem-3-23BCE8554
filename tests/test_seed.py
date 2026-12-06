import sys

from src.config import MarketConfig
from src.main import main
from src.market_env import MarketEnv


def _trajectory(seed: int) -> tuple[tuple[float, float], ...]:
    env = MarketEnv(MarketConfig(seed=seed), regime="normal")
    return tuple(
        (event.mid_price, event.signed_volume)
        for event in (env.step(99.9, 100.1, 1.0, 1.0) for _ in range(32))
    )


def test_seed_reproduces_trajectory_and_changes_it_for_another_seed() -> None:
    assert _trajectory(23) == _trajectory(23)
    assert _trajectory(23) != _trajectory(24)


def test_cli_seed_is_used_by_benchmark_and_printed(monkeypatch, capsys) -> None:
    called: list[tuple[int, int]] = []

    def fake_benchmark(steps: int, seed: int) -> dict:
        called.append((steps, seed))
        return {}

    monkeypatch.setattr("src.main.run_benchmark", fake_benchmark)
    monkeypatch.setattr(sys, "argv", ["main.py", "--steps", "1000", "--seed", "23"])

    main()

    assert called == [(1000, 23)]
    assert "seed=23" in capsys.readouterr().out
