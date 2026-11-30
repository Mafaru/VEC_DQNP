import pytest
from vec_sim.scheduling import MECQueue


def job(task_id, arrival_s, transmission_s=0.002, cpu_cycles=8e6,
        frequency_hz=2e9, deadline_s=0.010):
    return dict(task_id=task_id, arrival_s=arrival_s,
                transmission_s=transmission_s, cpu_cycles=cpu_cycles,
                frequency_hz=frequency_hz, deadline_s=deadline_s)


def test_single_task_no_wait():
    q = MECQueue(0, 4e9)
    r = q.submit(**job(0, 0.0))
    assert r.waiting_s == pytest.approx(0)
    assert r.computation_s == pytest.approx(.004)
    assert r.total_latency_s == pytest.approx(.006)
    assert r.completed_on_time


def test_second_task_waits_and_misses_deadline():
    q = MECQueue(0, 4e9)
    q.submit(**job(0, 0.0))
    r = q.submit(**job(1, 0.001, deadline_s=.008))
    assert r.waiting_s == pytest.approx(.003)
    assert r.total_latency_s == pytest.approx(.009)
    assert not r.completed_on_time


def test_idle_time_and_remaining_work():
    q = MECQueue(0, 4e9)
    r = q.submit(**job(0, .1))
    assert r.waiting_s == pytest.approx(0)
    assert q.remaining_work_s(.103) == pytest.approx(.003)
    assert q.remaining_work_s(.2) == pytest.approx(0)


def test_energy_and_frequency_tradeoff():
    q = MECQueue(0, 4e9)
    slow = q.submit(**job(0, 0, frequency_hz=2e9))
    q.reset()
    fast = q.submit(**job(0, 0, frequency_hz=4e9))
    assert fast.computation_s < slow.computation_s
    assert fast.computation_energy_j > slow.computation_energy_j


def test_reject_invalid_frequency_without_mutation():
    q = MECQueue(0, 4e9)
    with pytest.raises(ValueError):
        q.submit(**job(0, 0, frequency_hz=5e9))
    assert not q.history and q.available_at_s == 0


def test_reject_out_of_order_arrival_to_cpu():
    q = MECQueue(0, 4e9)
    q.submit(**job(0, .010))
    with pytest.raises(ValueError, match='chronological'):
        q.submit(**job(1, .001))
    assert len(q.history) == 1


def test_reset_clears_queue():
    q = MECQueue(0, 4e9)
    q.submit(**job(0, 0))
    q.reset()
    assert q.remaining_work_s(0) == 0
    assert q.history == []
