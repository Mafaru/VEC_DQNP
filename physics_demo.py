"""Run standalone physical models without changing the Gymnasium environment."""
import numpy as np
from vec_sim.models import Config
from vec_sim.channel import (distance_3d_m, path_loss_linear, noise_power_w,
    rayleigh_power_gain, transmission_rate_bps, transmission_time_s, transmission_energy_j)
from vec_sim.computation import computation_time_s, computation_energy_j

c = Config()
rng = np.random.default_rng(42)
vehicle_x, server_x = 100.0, 150.0
d = distance_3d_m(vehicle_x, server_x, c.server_height_m)
loss = path_loss_linear(d)
fade = rayleigh_power_gain(rng)
noise = noise_power_w(c.bandwidth_hz)
rate = transmission_rate_bps(c.bandwidth_hz, c.tx_power_w, fade, loss, noise)
size_bits, cycles, frequency = 15000.0, 9e6, 8e9
t_tx = transmission_time_s(size_bits, rate)
t_cpu = computation_time_s(cycles, frequency)
print(f"3D distance: {d:.2f} m")
print(f"Path loss: {10*np.log10(loss):.2f} dB [ASSUMED MODEL]")
print(f"Fading power gain: {fade:.4f}")
print(f"Transmission rate: {rate/1e6:.3f} Mbit/s")
print(f"Transmission time: {t_tx*1000:.3f} ms")
print(f"CPU time: {t_cpu*1000:.3f} ms")
print(f"Transmission energy: {transmission_energy_j(c.tx_power_w,t_tx):.6f} J")
print(f"CPU energy: {computation_energy_j(cycles,frequency):.6f} J")
print("NOTE: queueing, time evolution and reward NOT implemented yet.")
