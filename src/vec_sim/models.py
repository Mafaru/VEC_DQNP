from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    n_servers: int = 4             # ASSUMPTION: not specified in excerpt
    n_vehicles: int = 12           # ASSUMPTION: not specified in excerpt
    server_spacing_m: float = 300.0
    server_height_m: float = 10.0
    tx_power_w: float = 0.3
    bandwidth_hz: float = 20e6
    min_task_bits: float = 10e3
    max_task_bits: float = 20e3
    min_cpu_cycles: float = 8e6
    max_cpu_cycles: float = 10e6
    min_server_hz: float = 2e9
    max_server_hz: float = 16e9
    deadline_ms: tuple[tuple[float, float], ...] = ((190, 200), (180, 190), (170, 180))
    n_frequency_levels: int = 4    # ASSUMPTION: temporary discretization
    road_margin_m: float = 150.0   # ASSUMPTION
    reference_loss_db: float = 40.0  # ASSUMPTION
    path_loss_exponent: float = 3.0  # ASSUMPTION
    noise_density_dbm_hz: float = -174.0  # ASSUMPTION
    noise_figure_db: float = 7.0  # ASSUMPTION
    cpu_energy_coefficient: float = 1e-26
    priority_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)  # ASSUMPTION
    energy_weight: float = 0.1  # ASSUMPTION
    queue_observation_scale_s: float = 1.0  # ASSUMPTION
    decision_interval_s: float = 0.01  # ASSUMPTION: minimum elapsed time per action
    task_arrival_probability: float = 0.5  # ASSUMPTION: per class per decision
    vehicle_speed_min_m_s: float = -12.0  # ASSUMPTION
    vehicle_speed_max_m_s: float = 12.0  # ASSUMPTION
    empty_queue_penalty: float = -1.0  # ASSUMPTION
    arrival_mode: str = "per_decision"  # legacy or "poisson_time" (experimental)
    arrival_rate_per_class_hz: float = 20.0  # ASSUMPTION; only poisson_time
    max_episode_steps: int = 24  # ASSUMPTION

@dataclass(frozen=True)
class Vehicle:
    id: int
    x_m: float

@dataclass(frozen=True)
class MECServer:
    id: int
    x_m: float
    height_m: float
    max_frequency_hz: float

@dataclass(frozen=True)
class Task:
    id: int
    vehicle_id: int
    size_bits: float
    cpu_cycles: float
    deadline_s: float
    priority: int
    created_at_s: float = 0.0  # absolute generation time; deadline is relative to this
