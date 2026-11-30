import math
import numpy as np
import pytest
from vec_sim.channel import (distance_3d_m, path_loss_linear, noise_power_w,
    rayleigh_power_gain, transmission_rate_bps, transmission_time_s, transmission_energy_j)
from vec_sim.computation import computation_time_s, computation_energy_j


def test_geometry():
    assert distance_3d_m(0, 0, 10) == 10
    assert distance_3d_m(0, 30, 40) == 50


def test_distance_reduces_rate():
    noise = noise_power_w(20e6)
    near = transmission_rate_bps(20e6, .3, 1, path_loss_linear(30), noise)
    far = transmission_rate_bps(20e6, .3, 1, path_loss_linear(300), noise)
    assert near > far > 0
    assert transmission_time_s(15000, near) < transmission_time_s(15000, far)


def test_fading_and_power():
    n = noise_power_w(20e6)
    loss = path_loss_linear(100)
    low = transmission_rate_bps(20e6, .3, .2, loss, n)
    high = transmission_rate_bps(20e6, .3, 2, loss, n)
    assert high > low
    assert transmission_energy_j(.3, .1) == pytest.approx(.03)


def test_rayleigh_seed():
    a = np.random.default_rng(42)
    b = np.random.default_rng(42)
    assert [rayleigh_power_gain(a) for _ in range(5)] == [rayleigh_power_gain(b) for _ in range(5)]


def test_cpu_frequency_tradeoff():
    assert computation_time_s(9e6, 8e9) == pytest.approx(.001125)
    assert computation_time_s(9e6, 16e9) < computation_time_s(9e6, 8e9)
    assert computation_energy_j(9e6, 16e9) > computation_energy_j(9e6, 8e9)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        path_loss_linear(0)
    with pytest.raises(ValueError):
        computation_time_s(1, 0)
    assert math.isinf(transmission_time_s(100, 0))
