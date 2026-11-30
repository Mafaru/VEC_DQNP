import numpy as np
from gymnasium.utils.env_checker import check_env
from vec_sim import VECEnv

def test_gym_api():
    check_env(VECEnv(), skip_render_check=True)

def test_reproducible_reset():
    a, b = VECEnv(), VECEnv()
    obs_a, _ = a.reset(seed=42)
    obs_b, _ = b.reset(seed=42)
    np.testing.assert_array_equal(obs_a, obs_b)
    assert a.tasks == b.tasks
    assert a.vehicles == b.vehicles
    assert a.servers == b.servers

def test_parameters_and_actions():
    env = VECEnv()
    obs, _ = env.reset(seed=42)
    assert env.observation_space.contains(obs)
    assert len(env.candidates) == 3
    assert env.action_space.n == 3 * 4 * 4
    for task in env.candidates:
        lo, hi = env.cfg.deadline_ms[task.priority - 1]
        assert lo <= task.deadline_s * 1000 <= hi
    for action in range(env.action_space.n):
        p, k, f = env.decode_action(action)
        assert 1 <= p <= 3
        assert 0 <= k < env.cfg.n_servers
        assert 0 < f <= env.servers[k].max_frequency_hz
