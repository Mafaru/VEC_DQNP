# VEC Thesis — Phase 2C (integrated prototype)

This version extends Phase 2B. It integrates the wireless channel, FIFO MEC queues,
CPU latency/energy, deadline checks and a provisional reward into `VECEnv.step()`.

## Run on Windows PowerShell

From the extracted project folder (keep the existing `.venv` if updating):

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python integrated_demo.py
python -m pytest -q
```

`demo.py`, `physics_demo.py`, and `queue_demo.py` remain available. The initial
observation now contains **32** features (12 task + 12 radio + 8 MEC).
The action count remains **48** with the default configuration.

## Phase 2C mechanics

1. At `reset(seed=...)`, create static vehicles and servers, three candidate tasks,
   one FIFO CPU queue per server and a 3xK Rayleigh-faded transmission-rate matrix.
2. At `step(action)`, decode priority, server and CPU frequency.
3. Start the selected task's transmission at simulation clock `now_s`.
4. Advance the clock to the transmission completion event.
5. Enqueue its computation on the selected MEC server (FIFO, nonpreemptive).
6. Compute latency, energy, deadline success and provisional reward.
7. Create three new candidates and update fading rates; stop after
   `max_episode_steps` actions (`truncated=True`).

**Important:** `ServiceResult.cpu_end_s` may lie *after* the current simulation
clock. This is expected: the CPU reserves its future execution interval and
later transmissions can occur while it is busy.

## Scientific limitations / assumptions (must not be mistaken for paper specs)

- The model uses **sequential, non-overlapping radio transmissions** and a
  decision clock that advances by each chosen task's transmission time.
  This is **not** a full TDMA time-slot or concurrent-transmission event scheduler.
- Vehicles are **static** within an episode. No vehicle mobility or changing
  distance due to movement is modeled yet.
- A fresh candidate is generated for every priority class after each action;
  unselected tasks are discarded. **No persistent priority queues** yet.
- A server has a **single FIFO, nonpreemptive CPU**. Its work reservations can
  overlap subsequent radio transmissions, but CPU execution is serial.
- Path-loss reference 40 dB, exponent 3, noise figure 7 dB, noise density
  -174 dBm/Hz are provisional assumptions.
- Energy uses `E_tx = P * t_tx`, which is dimensionally standard but the paper's
  reported transmission-energy equation needs verification.
- Reward is **paper-inspired**, not validated as numerically identical to the
  authors' reward. Priority weights `(1,1,1)`, energy weight `0.1`, and seconds
  in the log-margin are provisional. This does **not** reproduce DQNP priority
  incentives yet.
- The 32-dimensional state uses normalized task data, Frobenius-normalized
  transmission rates and server queue/frequency data. Queue backlog is clipped
  for observation; long backlogs can therefore become indistinguishable.
- For extreme fading gains resulting in zero rate, `step` raises a clear error;
  a failure-action/timeout mechanism remains to be implemented.

**Do not train DQNP for publication or compare this prototype with the paper's
reported 86.7% completion rate.** First resolve time slots, mobility, candidate
persistence, reward calibration and physical parameters.

## Next work

Implement true event-driven multi-user TDMA and priority queues, mobile vehicles,
then validate the paper's MDP and reward before implementing Greedy/DQNB/DQNP.

## Fase 2D — Mobilità e code virtuali persistenti

Questa versione aggiunge tre code virtuali (`priority_queues`), una per classe.
L'agente vede solo il primo task di ogni coda (`candidates`); i task non
selezionati rimangono disponibili. Ogni decisione può generare un nuovo task
per classe con probabilità configurabile (`task_arrival_probability`, default
0.5). La configurazione è una **assunzione** e non un parametro verificato
del paper. Le code non hanno capienza massima in questo prototipo.

Ogni veicolo riceve una velocità longitudinale casuale e si muove lungo la
strada, riflettendo ai confini. Le posizioni cambiano al trascorrere del tempo;
la matrice delle velocità wireless viene ricalcolata dopo ogni decisione.

L'orologio avanza almeno `decision_interval_s` per azione; i tempi radio sono
ancora serializzati. Una classe vuota genera un'azione non valida con reward
negativa configurabile, senza inviare task al MEC.

**Limitazioni da non confondere con il paper:** le scadenze dei task rimasti
nelle code non vengono ancora consumate dal tempo di attesa lato controller;
non esiste una vera gestione a slot con arrivi esogeni indipendenti dalle
azioni; il modello TDMA non è completo; la reward e i parametri wireless sono
provvisori; il backlog non compare ancora esplicitamente nell'osservazione.
Questa versione è un prototipo didattico, NON una riproduzione fedele del MDP
pubblicato e NON va usata per misurare prestazioni scientifiche della DQNP.

Esecuzione:

```powershell
python dynamic_demo.py
python -m pytest -q
```
