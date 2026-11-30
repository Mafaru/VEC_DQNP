import numpy as np
from vec_sim import VECEnv
from vec_sim.models import Config


def test_backlog_persists_without_arrivals():
    env = VECEnv(Config(task_arrival_probability=0.0))
    env.reset(seed=42)
    other_head = env.candidates[1].id
    _, _, _, _, info = env.step(0)
    assert env.candidates[1].id == other_head
    assert info['backlog'] == (0, 1, 1)


def test_empty_priority_action_is_safe():
    env = VECEnv(Config(task_arrival_probability=0.0))
    env.reset(seed=42)
    env.step(0)
    _, reward, _, _, info = env.step(0)
    assert info['invalid_action'] and reward == -1.0
    assert env.candidates[0] is None


def test_mobility_stays_on_road():
    env = VECEnv(Config(task_arrival_probability=0.0))
    env.reset(seed=5)
    initial = [v.x_m for v in env.vehicles]
    env._move_vehicles(1000.0)
    assert all(0 <= v.x_m <= env.road_length_m for v in env.vehicles)
    assert any(v.x_m != x for v, x in zip(env.vehicles, initial))


def test_reproducible_dynamic_rollout():
    a, b = VECEnv(), VECEnv()
    a.reset(seed=33)
    b.reset(seed=33)
    for action in (0, 17, 35, 0, 17):
        x = a.step(action)
        y = b.step(action)
        np.testing.assert_array_equal(x[0], y[0])
        assert x[1:] == y[1:]
