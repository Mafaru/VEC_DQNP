"""MEC CPU primitives. No server scheduling or queueing yet."""


def computation_time_s(cpu_cycles: float, frequency_hz: float) -> float:
    if cpu_cycles < 0 or frequency_hz <= 0:
        raise ValueError("cpu_cycles must be >= 0 and frequency_hz > 0")
    return cpu_cycles / frequency_hz


def computation_energy_j(cpu_cycles: float, frequency_hz: float,
                         *, coefficient: float = 1e-26) -> float:
    """Dynamic CPU energy c*C*f^2, as specified in the studied paper."""
    if cpu_cycles < 0 or frequency_hz <= 0 or coefficient < 0:
        raise ValueError("Invalid CPU parameters")
    return coefficient * cpu_cycles * frequency_hz ** 2
