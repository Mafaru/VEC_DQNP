import pytest
import numpy as np
from vec_sim import VECEnv
from vec_sim.models import Config


def test_waiting_in_controller_counts_toward_deadline():
    env = VECEnv(Config(task_arrival_probability=0.0))
    env.reset(seed=42)
    # Make task 2 wait at the controller while other priority is served.
    env.step(0)
    _, _, _, _, info = env.step(16)  # P2, first server, lowest frequency
    assert not info["invalid_action"]
    assert info["task_age_s"] > 0
    assert info["end_to_end_latency_s"] == pytest.approx(info["task_age_s"] + info["latency_s"])
    assert info["completed_on_time"] == (info["end_to_end_latency_s"] <= info["deadline_s"] + 1e-12)


def test_observation_deadline_decreases_with_age():
    env = VECEnv(Config(task_arrival_probability=0.0))
    obs, _ = env.reset(seed=11)
    before = obs[4 + 2]  # P2 remaining deadline, normalized
    env.step(0)
    after = env._observation()[4 + 2]
    assert after < before


def test_poisson_arrivals_depend_on_elapsed_time_and_are_seeded():
    cfg = Config(arrival_mode="poisson_time", arrival_rate_per_class_hz=100.0)
    a, b = VECEnv(cfg), VECEnv(cfg)
    a.reset(seed=17)
    b.reset(seed=17)
    for action in (0, 16, 32, 0):
        x, y = a.step(action), b.step(action)
        np.testing.assert_array_equal(x[0], y[0])
        assert x[1:] == y[1:]
    assert len(a.tasks) > 3
    assert any(t.created_at_s > 0 for t in a.tasks)


def test_poisson_zero_rate_produces_no_new_tasks():
    env = VECEnv(Config(arrival_mode="poisson_time", arrival_rate_per_class_hz=0))
    env.reset(seed=9)
    env.step(0)
    assert len(env.tasks) == 3
