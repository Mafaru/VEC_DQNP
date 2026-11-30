"""Deterministic FIFO MEC scheduling primitives (Phase 2B).

Time is in seconds, energy in joules. A server has one non-preemptive CPU.
Offloading transmissions are assumed independent and can overlap; TDMA and
radio resource contention are NOT modeled yet. This is not the full paper MDP.
"""
from dataclasses import dataclass, field
import math

from .computation import computation_time_s, computation_energy_j


@dataclass(frozen=True)
class ServiceResult:
    task_id: int
    server_id: int
    arrival_s: float
    transmission_end_s: float
    cpu_start_s: float
    cpu_end_s: float
    transmission_s: float
    waiting_s: float
    computation_s: float
    total_latency_s: float
    deadline_s: float
    completed_on_time: bool
    transmission_energy_j: float
    computation_energy_j: float

    @property
    def total_energy_j(self) -> float:
        return self.transmission_energy_j + self.computation_energy_j


@dataclass
class MECQueue:
    """Single-CPU FIFO queue; future reservations are ordered by arrival to CPU.

    Call submit() with nondecreasing transmission_end_s for each server.
    If task transmissions finish out of order, sort events first (or use an
    event queue) before submitting. The CPU cannot execute tasks in parallel.
    """
    server_id: int
    max_frequency_hz: float
    available_at_s: float = 0.0
    history: list[ServiceResult] = field(default_factory=list)
    _last_transmission_end_s: float = field(default=0.0, repr=False)

    def __post_init__(self):
        if self.max_frequency_hz <= 0 or not math.isfinite(self.max_frequency_hz):
            raise ValueError('max_frequency_hz must be finite and positive')
        if self.available_at_s < 0 or not math.isfinite(self.available_at_s):
            raise ValueError('available_at_s must be finite and nonnegative')

    def submit(self, *, task_id: int, arrival_s: float, transmission_s: float,
               cpu_cycles: float, frequency_hz: float, deadline_s: float,
               transmission_energy_j: float = 0.0,
               cpu_energy_coefficient: float = 1e-26) -> ServiceResult:
        values = (arrival_s, transmission_s, cpu_cycles, frequency_hz,
                  deadline_s, transmission_energy_j, cpu_energy_coefficient)
        if any(not math.isfinite(x) for x in values):
            raise ValueError('All input values must be finite')
        if (arrival_s < 0 or transmission_s < 0 or cpu_cycles < 0 or
                deadline_s < 0 or transmission_energy_j < 0 or
                cpu_energy_coefficient < 0):
            raise ValueError('Times, cycles, deadline and energies must be nonnegative')
        if not (0 < frequency_hz <= self.max_frequency_hz):
            raise ValueError('Frequency must be positive and not exceed server capacity')
        tx_end = arrival_s + transmission_s
        if tx_end < self._last_transmission_end_s - 1e-12:
            raise ValueError('CPU arrival events must be submitted in chronological order')
        cpu_start = max(tx_end, self.available_at_s)
        waiting = cpu_start - tx_end
        cpu_duration = computation_time_s(cpu_cycles, frequency_hz)
        cpu_end = cpu_start + cpu_duration
        latency = cpu_end - arrival_s
        result = ServiceResult(
            task_id=task_id, server_id=self.server_id, arrival_s=arrival_s,
            transmission_end_s=tx_end, cpu_start_s=cpu_start, cpu_end_s=cpu_end,
            transmission_s=transmission_s, waiting_s=waiting,
            computation_s=cpu_duration, total_latency_s=latency,
            deadline_s=deadline_s, completed_on_time=latency <= deadline_s,
            transmission_energy_j=transmission_energy_j,
            computation_energy_j=computation_energy_j(
                cpu_cycles, frequency_hz, coefficient=cpu_energy_coefficient),
        )
        self.available_at_s = cpu_end
        self._last_transmission_end_s = tx_end
        self.history.append(result)
        return result

    def remaining_work_s(self, now_s: float) -> float:
        """Reserved CPU time until idle, including already queued jobs."""
        if not math.isfinite(now_s) or now_s < 0:
            raise ValueError('now_s must be finite and nonnegative')
        return max(0.0, self.available_at_s - now_s)

    def reset(self) -> None:
        self.available_at_s = 0.0
        self._last_transmission_end_s = 0.0
        self.history.clear()
