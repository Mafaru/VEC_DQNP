import pytest
from vec_sim import VECEnv
from vec_sim.models import Config, Vehicle
from vec_sim.event_scheduler import EventScheduler


def test_events_order_and_future():
    q = EventScheduler()
    q.schedule(2, 'cpu_end', 0)
    q.schedule(1, 'tx_end', 0)
    q.schedule(1, 'cpu_start', 0)
    assert [e.kind for e in q.pop_until(1)] == ['tx_end', 'cpu_start']
    assert [e.kind for e in q.pop_until(2)] == ['cpu_end']


def test_completion_is_not_prediction():
    env = VECEnv(Config(task_arrival_probability=0, min_server_hz=2e9, max_server_hz=2e9))
    env.reset(seed=42)
    env._rates_bps[0, 0] = 20e6
    _, _, _, _, info = env.step(0)
    assert info['task_status'] == 'computing'
    assert env.task_statistics()['completed'] == 0
    env.clock.advance_to(info['cpu_end_s'])
    env._process_events(env.clock.now_s)
    assert env.task_statistics()['completed'] == 1


def test_expiry_and_accounting():
    env = VECEnv(Config(task_arrival_probability=0, decision_interval_s=.3))
    env.reset(seed=42)
    env._rates_bps[0, 0] = 20e6
    env.step(0)
    counts = env.task_statistics()
    assert counts['expired'] == 2
    assert sum(v for k, v in counts.items() if k != 'generated') == counts['generated']
    assert all(t is None for t in env.candidates)
    env.reset(seed=42)
    assert env.task_statistics()['controller'] == 3
    assert not env.event_history


def test_reflection_direction():
    env = VECEnv(Config(n_vehicles=1))
    env.reset(seed=42)
    env.vehicles = [Vehicle(0, env.road_length_m - 1)]
    env.vehicle_speeds_m_s[0] = 10
    env._move_vehicles(.2)
    assert env.vehicles[0].x_m == pytest.approx(env.road_length_m - 1)
    assert env.vehicle_speeds_m_s[0] == -10
    env._move_vehicles(.1)
    assert env.vehicles[0].x_m == pytest.approx(env.road_length_m - 2)
