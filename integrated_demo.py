"""Demonstrate integrated physical scheduling without training an RL agent."""
from vec_sim import VECEnv


def main():
    env = VECEnv()
    obs, info = env.reset(seed=42)
    print(f"Initial observation: {obs.shape}, action count: {env.action_space.n}")
    for t in range(6):
        # Select first priority, first server, highest available CPU frequency.
        action = env.cfg.n_frequency_levels - 1
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"{t+1}: t={info['time_s']*1000:.2f}ms, "
              f"tx={info['transmission_s']*1000:.2f}ms, "
              f"wait={info['waiting_s']*1000:.2f}ms, "
              f"cpu={info['computation_s']*1000:.2f}ms, "
              f"success={info['completed_on_time']}, "
              f"E={info['energy_j']:.4f}J, reward={reward:.5f}")
        if terminated or truncated:
            break


if __name__ == '__main__':
    main()
