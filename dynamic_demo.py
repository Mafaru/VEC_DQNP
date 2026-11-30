from vec_sim import VECEnv

env = VECEnv()
obs, info = env.reset(seed=42)
print('Initial backlog:', tuple(map(len, env.priority_queues)))
for i, action in enumerate([0, 16, 32, 0, 16, 32], 1):
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"Decision {i}: time={info['time_s']:.5f}s, "
          f"priority={info['priority']}, backlog={info['backlog']}, "
          f"reward={reward:.5f}, invalid={info['invalid_action']}")
    if terminated or truncated:
        break
