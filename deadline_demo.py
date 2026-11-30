from vec_sim import VECEnv
from vec_sim.models import Config

cfg = Config(arrival_mode="poisson_time", arrival_rate_per_class_hz=20.0)
env = VECEnv(cfg)
env.reset(seed=42)
for action in (0, 16, 32, 0, 16, 32):
    _, reward, _, _, info = env.step(action)
    if info["invalid_action"]:
        print(f"t={info['time_s']:.4f}s: empty queue; backlog={info['backlog']}")
    else:
        print(f"t={info['time_s']:.4f}s task={info['task_id']} "
              f"age={info['task_age_s']*1000:.2f}ms "
              f"total={info['end_to_end_latency_s']*1000:.2f}ms "
              f"deadline={info['deadline_s']*1000:.2f}ms "
              f"ok={info['completed_on_time']} backlog={info['backlog']} "
              f"reward={reward:.4f}")
