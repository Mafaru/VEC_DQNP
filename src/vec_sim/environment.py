"""Gymnasium VEC environment: Phase 2F dynamic prototype.

Physical links, FIFO CPU queues, deadlines, energy and a configurable reward
are now active. IMPORTANT LIMITATIONS: sequential radio transmissions (not a
verified TDMA model), per-decision or Poisson task arrivals, persistent
priority queues, reflecting vehicle motion, and provisional reward parameters. NOT a faithful
paper reproduction; do not use results as published DQNP benchmark.
"""
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .models import Config, Vehicle, MECServer, Task
from .channel import (distance_3d_m, path_loss_linear, noise_power_w,
                      rayleigh_power_gain, transmission_rate_bps,
                      transmission_time_s, transmission_energy_j)
from .scheduling import MECQueue
from .event_scheduler import SimulationClock, EventScheduler


class VECEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, config: Config | None = None, render_mode=None):
        super().__init__()
        self.cfg = config or Config()
        self.render_mode = render_mode
        c = self.cfg
        if c.n_servers <= 0 or c.n_vehicles <= 0 or c.n_frequency_levels <= 0:
            raise ValueError("Counts must be positive")
        if c.arrival_mode not in ("per_decision", "poisson_time"):
            raise ValueError("arrival_mode must be per_decision or poisson_time")
        if c.arrival_rate_per_class_hz < 0 or not math.isfinite(c.arrival_rate_per_class_hz):
            raise ValueError("arrival_rate_per_class_hz must be finite and nonnegative")
        self.road_length_m = (c.n_servers - 1) * c.server_spacing_m + 2 * c.road_margin_m
        self.action_space = spaces.Discrete(3 * c.n_servers * c.n_frequency_levels)
        # P tasks x 4, P*K radio rates, K x 2 (queue work + max frequency)
        self.observation_space = spaces.Box(low=0.0, high=1.0,
            shape=(3 * 4 + 3 * c.n_servers + 2 * c.n_servers,), dtype=np.float32)
        self.vehicles = []
        self.servers = []
        self.tasks = []
        self.candidates = [] #primo task disponibile per ogni priorità
        self.queues = [] #code di elaborazione dei server 
        self.clock = SimulationClock()
        self.events = EventScheduler()
        self.task_status = {} # stato effettivo di ogni task
        self.service_results = {} # prenotazioni MEC e previsione della deadline
        self.event_history = [] # eventi effettivamente avvenuti
        self._rates_bps = np.zeros((3, c.n_servers)) #matrice dei tassi di trasmissione per ogni priorità e server
        self._step = 0
        self.priority_queues = [[] for _ in range(3)] #code prima dell'offloading, una per priorità
        self.vehicle_speeds_m_s = np.zeros(c.n_vehicles)
        self.next_arrival_s = np.full(3, math.inf) # prossimo arrivo per ciascuna classe

    def _refresh_links(self):
        c = self.cfg
        noise = noise_power_w(c.bandwidth_hz, density_dbm_hz=c.noise_density_dbm_hz,
                              noise_figure_db=c.noise_figure_db)
        for i, task in enumerate(self.candidates):
            if task is None:
                self._rates_bps[i, :] = 0.0
                continue
            vehicle = self.vehicles[task.vehicle_id]
            for k, server in enumerate(self.servers):
                distance = distance_3d_m(vehicle.x_m, server.x_m, server.height_m)
                loss = path_loss_linear(distance, reference_loss_db=c.reference_loss_db, #attenuazione del segnale dovuta alla propagazione.
                                        exponent=c.path_loss_exponent)
                fading = rayleigh_power_gain(self.np_random) #genera un guadagno casuale che rappresenta il fading
                self._rates_bps[i, k] = transmission_rate_bps(
                    c.bandwidth_hz, c.tx_power_w, fading, loss, noise)

    def _observation(self): # costruisce il vettore numerico che rappresenta lo stato dell'ambiente e sarà l'input della DQNP
        c = self.cfg
        features = [] # lista in cui vengono raccolti i valori dello stato
        for task in self.candidates:
            if task is None:
                features.extend((0.0, 0.0, 0.0, 0.0))
                continue
            features.extend(( # normalizzazione delle caratteristiche del task rispetto ai valori massimi definiti nella configurazione
                task.size_bits / c.max_task_bits,
                             task.cpu_cycles / c.max_cpu_cycles,
                             max(0.0, task.deadline_s - (self.clock.now_s - task.created_at_s)) / 0.2, # deadline residua normalizzata
                             task.priority / 3.0))
        # Frobenius-normalized radio matrix as in the paper preprocessing.
        norm = float(np.linalg.norm(self._rates_bps)) # normalizzazione della matrice dei tassi di trasmissione
        features.extend((self._rates_bps / norm if norm > 0 else
                         np.zeros_like(self._rates_bps)).ravel())
        for server, queue in zip(self.servers, self.queues): # normalizzazione caratteristiche del server e della coda di elaborazione rispetto ai valori massimi definiti nella configurazione
            remaining = queue.remaining_work_s(self.clock.now_s)
            features.extend((min(remaining / c.queue_observation_scale_s, 1.0),
                             server.max_frequency_hz / c.max_server_hz))
        return np.asarray(features, dtype=np.float32)

    def _make_task(self, priority, created_at_s=None): # Genera un nuovo task casuale appartenente alla classe di priorità indicata.
        c = self.cfg
        lo, hi = c.deadline_ms[priority - 1]
        vehicle = self.vehicles[int(self.np_random.integers(c.n_vehicles))]
        task = Task(
            len(self.tasks),
            vehicle.id,
            float(self.np_random.uniform(c.min_task_bits, c.max_task_bits)),
            float(self.np_random.uniform(c.min_cpu_cycles, c.max_cpu_cycles)),
            float(self.np_random.uniform(lo, hi)) / 1000.0, priority, #il diviso 1000 trasforma i millisecondi in secondi
            self.clock.now_s if created_at_s is None else float(created_at_s))
        self.tasks.append(task)
        self.task_status[task.id] = "controller"
        self.events.schedule(task.created_at_s + task.deadline_s, "expire", task.id)
        self.priority_queues[priority - 1].append(task)

    def _update_candidates(self): #Aggiorna i task che l'agente può selezionare e ricalcola i tassi di trasmissione per ogni priorità e server.
        self.candidates = [q[0] if q else None for q in self.priority_queues]
        self._refresh_links()

    def _move_vehicles(self, elapsed_s): #Aggiorna la posizione di tutti i veicoli dopo un intervallo di tempo
        # Reflect at both road ends: no vehicle silently disappears.
        length = self.road_length_m
        updated = []
        for i, (v, speed) in enumerate(zip(self.vehicles, self.vehicle_speeds_m_s)):
            position = (v.x_m + speed * elapsed_s) % (2 * length) #formula del moto rettilineo uniforme con riflessione ai bordi della strada
            if position > length: #Quando la posizione supera la lunghezza della strada, viene riflessa.
                position = 2 * length - position
                self.vehicle_speeds_m_s[i] = -speed
            # Ai bordi esatti la velocità deve puntare verso l'interno.
            if position == 0:
                self.vehicle_speeds_m_s[i] = abs(speed)
            elif position == length:
                self.vehicle_speeds_m_s[i] = -abs(speed)
            updated.append(Vehicle(v.id, float(position)))
        self.vehicles = updated

    def _arrive_tasks(self): #Simula l'arrivo di nuovi task durante l'esecuzione.
        for p in range(1, 4):
            if self.np_random.random() < self.cfg.task_arrival_probability:
                self._make_task(p)

    def _advance_dynamics(self, old_s, new_s):
        """Advance vehicles and generate arrivals over (old_s, new_s].

        Poisson events use exponential inter-arrival times, sampled independently
        for each priority class. The legacy mode remains available for comparison.
        """
        if self.cfg.arrival_mode == "per_decision":
            self._move_vehicles(new_s - old_s)
            self._arrive_tasks()
            return
        rate = self.cfg.arrival_rate_per_class_hz
        if rate > 0:
            for i in range(3):
                while self.next_arrival_s[i] <= new_s:
                    event_s = float(self.next_arrival_s[i])
                    self._make_task(i + 1, created_at_s=event_s)
                    self.next_arrival_s[i] = event_s + self.np_random.exponential(1.0 / rate)
        self._move_vehicles(new_s - old_s)

    def _process_events(self, until_s):
        # Le prenotazioni CPU non sono completamenti: aggiorniamo gli stati solo
        # quando il tempo simulato raggiunge il relativo evento.
        for event in self.events.pop_until(until_s):
            task_id = event.task_id
            if event.kind == "expire":
                if self.task_status[task_id] != "controller":
                    continue
                task = self.tasks[task_id]
                self.priority_queues[task.priority - 1].remove(task)
                self.task_status[task_id] = "expired"
            elif event.kind == "tx_end":
                self.task_status[task_id] = "mec_waiting"
            elif event.kind == "cpu_start":
                self.task_status[task_id] = "computing"
            elif event.kind == "cpu_end":
                _, on_time = self.service_results[task_id]
                self.task_status[task_id] = "completed" if on_time else "completed_late"
            self.event_history.append(event)

    def task_statistics(self):
        # Le categorie sono disgiunte: la somma degli stati coincide con i task generati.
        states = ("controller", "transmitting", "mec_waiting", "computing",
                  "completed", "completed_late", "expired")
        counts = dict.fromkeys(states, 0)
        for status in self.task_status.values():
            counts[status] += 1
        return {"generated": len(self.tasks), **counts}

    def reset(self, *, seed=None, options=None): #Inizializza un nuovo episodio della simulazione
        super().reset(seed=seed)
        c = self.cfg
        self._step = 0
        self.clock = SimulationClock()
        self.events = EventScheduler()
        self.task_status = {} # stato effettivo di ogni task
        self.service_results = {} # prenotazioni MEC e previsione della deadline
        self.event_history = [] # eventi effettivamente avvenuti
        self.priority_queues = [[] for _ in range(3)]
        self.tasks = []
        self.next_arrival_s = np.full(3, math.inf) # prossimo arrivo per ciascuna classe
        self.servers = [MECServer(
                                  i, 
                                  c.road_margin_m + i * c.server_spacing_m,
                                  c.server_height_m,
                                  float(self.np_random.uniform(c.min_server_hz, c.max_server_hz))
                        )
                        for i in range(c.n_servers)]
        self.vehicles = [Vehicle(
                                 i,
                                 float(self.np_random.uniform(0, self.road_length_m))
                                 )
                         for i in range(c.n_vehicles)]
        self.queues = [MECQueue(s.id, s.max_frequency_hz) for s in self.servers]
        self.vehicle_speeds_m_s = self.np_random.uniform(
            c.vehicle_speed_min_m_s, c.vehicle_speed_max_m_s, c.n_vehicles)
        for priority in range(1, 4):
            self._make_task(priority)
        if c.arrival_mode == "poisson_time" and c.arrival_rate_per_class_hz > 0:
            self.next_arrival_s = self.np_random.exponential(
                1.0 / c.arrival_rate_per_class_hz, size=3)
        self._update_candidates()
        return self._observation(), {"phase": "dynamic_prototype", "time_s": 0.0}

    def decode_action(self, action: int): #Converte l'azione numerica scelta dall'agente nella tripla: a = (priorità, indice del server, frequenza di elaborazione)
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}")
        c = self.cfg
        freq_index = action % c.n_frequency_levels
        server_index = (action // c.n_frequency_levels) % c.n_servers
        priority = action // (c.n_frequency_levels * c.n_servers) + 1
        server = self.servers[server_index]
        frequency_hz = server.max_frequency_hz * (freq_index + 1) / c.n_frequency_levels
        return priority, server_index, frequency_hz

    def step(self, action): #Riceve una decisione dell'agente, esegue l'offloading del task selezionato, calcola latenza, consumo energetico e reward, aggiorna la simulazione e restituisce il nuovo stato.
        p, k, frequency = self.decode_action(int(action))
        selected = self.candidates[p - 1]
        if selected is None:
            start_s = self.clock.now_s
            self.clock.advance_to(start_s + self.cfg.decision_interval_s)
            self._advance_dynamics(start_s, self.clock.now_s)
            self._process_events(self.clock.now_s)
            self._update_candidates()
            self._step += 1
            truncated = self._step >= self.cfg.max_episode_steps
            info = {"invalid_action": True, "priority": p, "time_s": self.clock.now_s,
                    "backlog": tuple(map(len, self.priority_queues)),
                    "task_statistics": self.task_statistics()}
            return self._observation(), float(self.cfg.empty_queue_penalty), False, truncated, info
        vehicle = self.vehicles[selected.vehicle_id]
        server = self.servers[k]
        distance = distance_3d_m(vehicle.x_m, server.x_m, server.height_m)
        rate = float(self._rates_bps[p - 1, k])
        tx_s = transmission_time_s(selected.size_bits, rate)
        # A zero-rate link cannot schedule a finite completion event.
        if not math.isfinite(tx_s):
            raise RuntimeError("Zero-rate link: a failure-action model is not yet implemented")
        arrival_s = self.clock.now_s
        tx_end_s = arrival_s + tx_s
        result = self.queues[k].submit(
            task_id=selected.id, arrival_s=arrival_s, transmission_s=tx_s,
            cpu_cycles=selected.cpu_cycles, frequency_hz=frequency,
            deadline_s=selected.deadline_s,
            transmission_energy_j=transmission_energy_j(self.cfg.tx_power_w, tx_s),
            cpu_energy_coefficient=self.cfg.cpu_energy_coefficient)
        # Deadline is measured from task creation, not offloading decision.
        # MECQueue reports latency relative to radio transmission start.
        task_age_s = max(0.0, arrival_s - selected.created_at_s)
        end_to_end_latency_s = task_age_s + result.total_latency_s
        deadline_met = end_to_end_latency_s <= selected.deadline_s + 1e-12
        # Paper-inspired reward, but beta values and dimensional normalization
        # are provisional; latency margin is expressed in seconds here.
        time_bonus = (self.cfg.priority_weights[p - 1] *
                      math.log2(1.0 + max(0.0, selected.deadline_s - end_to_end_latency_s))
                      if deadline_met else 0.0)
        reward = time_bonus - self.cfg.energy_weight * math.log2(1.0 + result.total_energy_j)
        self.priority_queues[p - 1].pop(0)
        self.task_status[selected.id] = "transmitting"
        self.service_results[selected.id] = (result, deadline_met)
        self.events.schedule(result.transmission_end_s, "tx_end", selected.id)
        self.events.schedule(result.cpu_start_s, "cpu_start", selected.id)
        self.events.schedule(result.cpu_end_s, "cpu_end", selected.id)
        self.clock.advance_to(max(tx_end_s, arrival_s + self.cfg.decision_interval_s))
        self._advance_dynamics(arrival_s, self.clock.now_s)
        self._process_events(self.clock.now_s)
        self._update_candidates()
        self._step += 1
        terminated = False
        truncated = self._step >= self.cfg.max_episode_steps
        info = {"phase": "integrated_prototype", "task_id": selected.id,
                "priority": p, "server_id": k, "frequency_hz": frequency,
                "distance_m": distance, "rate_bps": rate,
                "transmission_s": result.transmission_s,
                "waiting_s": result.waiting_s,
                "computation_s": result.computation_s,
                "latency_s": result.total_latency_s,
                "task_age_s": task_age_s,
                "end_to_end_latency_s": end_to_end_latency_s,
                "task_created_at_s": selected.created_at_s,
                "deadline_s": selected.deadline_s,
                "energy_j": result.total_energy_j,
                "completed_on_time": deadline_met, # previsione, non completamento effettivo
                "task_status": self.task_status[selected.id],
                "cpu_end_s": result.cpu_end_s,
                "time_s": self.clock.now_s,
                "reward_is_placeholder": False,
                "invalid_action": False, "backlog": tuple(map(len, self.priority_queues)),
                    "task_statistics": self.task_statistics()}
        return self._observation(), float(reward), terminated, truncated, info

    def render(self):
        return (f"Vehicles: {len(self.vehicles)} | Servers: {len(self.servers)} | "
                f"Tasks: {len(self.tasks)} | Time: {self.clock.now_s:.6f}s")
