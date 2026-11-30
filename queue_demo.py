"""Demonstrate FIFO queueing and deadlines independently of RL."""
from vec_sim.scheduling import MECQueue


def main():
    queue = MECQueue(server_id=0, max_frequency_hz=4e9)
    jobs = [
        dict(task_id=0, arrival_s=0.000, transmission_s=0.002,
             cpu_cycles=8e6, frequency_hz=2e9, deadline_s=0.010,
             transmission_energy_j=0.0006),
        dict(task_id=1, arrival_s=0.001, transmission_s=0.002,
             cpu_cycles=10e6, frequency_hz=2e9, deadline_s=0.008,
             transmission_energy_j=0.0006),
        dict(task_id=2, arrival_s=0.003, transmission_s=0.001,
             cpu_cycles=8e6, frequency_hz=4e9, deadline_s=0.004,
             transmission_energy_j=0.0003),
    ]
    print('MEC 0: FIFO, CPU unica, nessuna preemption')
    for job in jobs:
        result = queue.submit(**job)
        print(f'Task {result.task_id}: TX={result.transmission_s*1000:.1f} ms | '
              f'attesa={result.waiting_s*1000:.1f} ms | '
              f'CPU={result.computation_s*1000:.1f} ms | '
              f'totale={result.total_latency_s*1000:.1f} ms | '
              f'deadline={result.deadline_s*1000:.1f} ms | '
              f'successo={result.completed_on_time} | '
              f'energia={result.total_energy_j:.6f} J')
    print(f'CPU prenotata fino a t={queue.available_at_s*1000:.1f} ms')


if __name__ == '__main__':
    main()
