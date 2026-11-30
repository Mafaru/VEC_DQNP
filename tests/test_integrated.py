import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from vec_sim import VECEnv
from vec_sim.models import Config
from vec_sim.event_scheduler import SimulationClock


def test_event_clock_monotonic():
    clock = SimulationClock()
    clock.advance_to(1.0)
    with pytest.raises(ValueError):
        clock.advance_to(0.9)


def test_gym_integrated():
    check_env(VECEnv(), skip_render_check=True)


def test_deterministic_rollout():
    a, b = VECEnv(), VECEnv()
    a.reset(seed=123)
    b.reset(seed=123)
    for action in [0, 3, 17, 9]:
        oa, ra, ta, ua, ia = a.step(action)
        ob, rb, tb, ub, ib = b.step(action)
        np.testing.assert_array_equal(oa, ob)
        assert (ra, ta, ua, ia) == (rb, tb, ub, ib)


def test_queue_and_deadline_accounting():
    env = VECEnv(Config(task_arrival_probability=1.0))
    env.reset(seed=42)
    last_clock = 0.0
    for _ in range(6):
        _, _, _, _, info = env.step(0)
        assert info['time_s'] > last_clock
        last_clock = info['time_s']
        assert info['latency_s'] == pytest.approx(
            info['transmission_s'] + info['waiting_s'] + info['computation_s'])
        assert info['energy_j'] >= 0
        assert not info['reward_is_placeholder']
    assert len(env.queues[0].history) == 6


def test_truncation():
    env = VECEnv(Config(max_episode_steps=2))
    env.reset(seed=7)
    _, _, terminated, truncated, _ = env.step(0)
    assert not terminated and not truncated
    _, _, terminated, truncated, _ = env.step(0)
    assert not terminated and truncated
