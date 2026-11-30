"""Wireless-link primitives for VEC simulation.

Assumptions (NOT verified paper specifications): log-distance path loss,
reference loss 40 dB at 1 m, exponent 3, thermal noise density -174 dBm/Hz,
noise figure 7 dB. Rayleigh block fading: power gain ~ Exp(mean=1).
All units are SI. Do not treat these defaults as reproduced paper parameters.
"""
import math
import numpy as np


def distance_3d_m(vehicle_x_m: float, server_x_m: float, height_m: float) -> float:
    if height_m < 0:
        raise ValueError("height_m must be nonnegative")
    return math.hypot(vehicle_x_m - server_x_m, height_m)


def path_loss_linear(distance_m: float, *, reference_loss_db: float = 40.0,
                     exponent: float = 3.0, reference_distance_m: float = 1.0) -> float:
    """Return attenuation L >= 1 (power divisor), not received gain."""
    if distance_m <= 0 or reference_distance_m <= 0 or exponent <= 0:
        raise ValueError("Distances and exponent must be positive")
    effective_distance = max(distance_m, reference_distance_m)
    loss_db = reference_loss_db + 10.0 * exponent * math.log10(effective_distance / reference_distance_m)
    return 10.0 ** (loss_db / 10.0)


def noise_power_w(bandwidth_hz: float, *, density_dbm_hz: float = -174.0,
                  noise_figure_db: float = 7.0) -> float:
    if bandwidth_hz <= 0:
        raise ValueError("bandwidth_hz must be positive")
    return 10.0 ** ((density_dbm_hz + 10.0 * math.log10(bandwidth_hz) + noise_figure_db - 30.0) / 10.0)


def rayleigh_power_gain(rng: np.random.Generator) -> float:
    """Unit-mean exponential power gain |h|^2 for Rayleigh amplitude fading."""
    return float(rng.exponential(1.0))


def transmission_rate_bps(bandwidth_hz: float, tx_power_w: float,
                          fading_power_gain: float, path_loss: float,
                          noise_w: float) -> float:
    if bandwidth_hz <= 0 or tx_power_w < 0 or fading_power_gain < 0 or path_loss < 1 or noise_w <= 0:
        raise ValueError("Invalid physical link parameters")
    snr_linear = tx_power_w * fading_power_gain / (path_loss * noise_w)
    return bandwidth_hz * math.log2(1.0 + snr_linear)


def transmission_time_s(size_bits: float, rate_bps: float) -> float:
    if size_bits < 0 or rate_bps < 0:
        raise ValueError("size_bits and rate_bps must be nonnegative")
    if rate_bps == 0:
        return math.inf if size_bits > 0 else 0.0
    return size_bits / rate_bps


def transmission_energy_j(tx_power_w: float, duration_s: float) -> float:
    """Conventional energy E=P*t; paper energy expression needs verification."""
    if tx_power_w < 0 or duration_s < 0:
        raise ValueError("Power and duration must be nonnegative")
    return tx_power_w * duration_s
