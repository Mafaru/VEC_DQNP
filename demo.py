from vec_sim import VECEnv

env = VECEnv()
obs, info = env.reset(seed=42)
print("Environment:", env.render())
print("Observation shape:", obs.shape)
print("Action count:", env.action_space.n)
print("\nServers:")
for s in env.servers:
    print(f"  MEC {s.id}: x={s.x_m:.1f} m, max CPU={s.max_frequency_hz/1e9:.2f} GHz")
print("\nVehicles (first five):")
for v in env.vehicles[:5]:
    print(f"  Vehicle {v.id}: x={v.x_m:.1f} m")
print("\nTask candidates:")
for t in env.candidates:
    print(f"  Class {t.priority}: vehicle={t.vehicle_id}, size={t.size_bits:.0f} bits, "
          f"cycles={t.cpu_cycles:.0f}, deadline={t.deadline_s*1000:.1f} ms")
obs, reward, terminated, truncated, info = env.step(0)
print("\nSample action outcome:", info)
print("WARNING: reward is a placeholder. No RL training yet.")
