"""Event-clock helpers for a sequential offloading prototype.

The decision clock advances to the completion of each chosen radio transmission.
CPU work can overlap subsequent transmissions; only one radio transmission is
scheduled at a time. This is an explicit simplifying assumption, NOT full TDMA.
"""
from dataclasses import dataclass
import math


@dataclass
class SimulationClock:
    now_s: float = 0.0

    def advance_to(self, time_s: float) -> None:
        if not math.isfinite(time_s) or time_s < self.now_s:
            raise ValueError("Event times must be finite and nondecreasing")
        self.now_s = time_s


from heapq import heappush, heappop
from dataclasses import field


@dataclass(order=True, frozen=True)
class Event:
    time_s: float
    sequence: int
    kind: str = field(compare=False)
    task_id: int = field(compare=False)


class EventScheduler:
    """Coda cronologica; a parità di tempo vale l'ordine di inserimento."""
    def __init__(self):
        self._heap = []
        self._sequence = 0

    def schedule(self, time_s, kind, task_id):
        if not math.isfinite(time_s) or time_s < 0:
            raise ValueError('Invalid event time')
        heappush(self._heap, Event(time_s, self._sequence, kind, task_id))
        self._sequence += 1

    def pop_until(self, time_s):
        while self._heap and self._heap[0].time_s <= time_s:
            yield heappop(self._heap)
