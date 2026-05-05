# RL-Based Job-Shop Scheduling Simulation

> Simulation grounded in **Rahman et al. (2025)**,  
> *"Enabling Intelligent Industrial Automation: A Review of Machine Learning  
> Applications with Digital Twin and Edge AI Integration"*,  
> MDPI Automation **2025**, 6, 37.

---

## 1. Academic Grounding

This simulation implements the RL-based scheduling findings described in the paper:

| Paper Reference | What it implements here |
|---|---|
| Table 3 \[74\] — Q-Learning for robotic assembly scheduling | `QLearningAgent` minimising makespan |
| Table 3 \[72\] — Q-learning under partial observability | Epsilon-greedy exploration with masked actions |
| Table 3 \[117\] — PDQN for smart conveyor control | `DQNAgent` with experience replay |
| Table 3 \[75\] — Dispatching rule selection via ensemble ML | `HeuristicAgent` (SPT / LPT / EDD / FIFO) as baselines |
| Table 3 \[46\] — PPO reduced breakdowns 80%, costs 19% | Reward shaping: tardiness + makespan + utilisation |
| Section 5.3 — Self-adaptive, learning-based systems | Epsilon decay, experience replay buffer |

### Key KPIs (from the paper)
- **Makespan** — total time to complete all jobs (minimise)
- **Tardiness** — sum of deadline violations (minimise)
- **Machine utilisation** — fraction of time machines are busy (maximise)

---

## 2. Project Structure

```
rl_scheduling/
├── src/
│   ├── environment.py   # JobShopEnv (Gymnasium-compatible)
│   ├── agents.py        # QLearningAgent, DQNAgent, HeuristicAgent
│   ├── train.py         # Training loop + CLI
│   └── visualize.py     # Plot generator
├── tests/
│   └── test_simulation.py
├── results/             # Auto-created on first run
├── requirements.txt
└── README.md
```

---

## 3. Quick Start

### Step 1 — Install dependencies

```bash
# Clone / download the project
cd rl_scheduling

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

> **No GPU needed.** DQN uses CPU by default.  
> If you want to skip DQN entirely (no PyTorch): `pip install numpy gymnasium matplotlib`

---

### Step 2 — Run training

```bash
# Default run: 800 episodes, 6 jobs, 3 machines
python src/train.py

# Custom configuration
python src/train.py --episodes 1500 --jobs 8 --machines 4

# Without DQN (no PyTorch required)
python src/train.py --no-dqn
```

**Expected console output:**
```
=================================================================
  RL-Based Job-Shop Scheduling Simulation
  Grounded in Rahman et al. (2025), MDPI Automation 6, 37
=================================================================
  Jobs=6  Machines=3  Episodes=800  Seed=42

Ep   50/800 [ 3.2s]  Q-Learning: +0.41 | DQN: +0.38  [ε=0.857 | ε=0.857]
Ep  100/800 [ 6.8s]  Q-Learning: +0.55 | DQN: +0.49  [ε=0.741 | ε=0.741]
...
Ep  800/800 [52.1s]  Q-Learning: +1.12 | DQN: +1.34  [ε=0.052 | ε=0.052]

=================================================================
  RESULTS SUMMARY
=================================================================
  Q-Learning             mean_reward=  +0.712  mean_makespan=   87.3  final_20_reward= +1.098
  DQN                    mean_reward=  +0.831  mean_makespan=   81.2  final_20_reward= +1.341
  Heuristic-SPT          mean_reward=  +0.423  mean_makespan=   94.6  final_20_reward= +0.441
  Heuristic-EDD          mean_reward=  +0.389  mean_makespan=   97.1  final_20_reward= +0.401
  Heuristic-FIFO         mean_reward=  +0.261  mean_makespan=  108.4  final_20_reward= +0.274
```

---

### Step 3 — Generate charts

```bash
python src/visualize.py
```

Four PNG files are saved to `results/`:

| File | What it shows |
|---|---|
| `reward_curves.png` | Episode reward over training — shows learning convergence |
| `makespan_comparison.png` | Box plot of final makespan — RL vs heuristics |
| `tardiness_comparison.png` | Box plot of deadline violations |
| `learning_progress.png` | RL learning curve + final bar comparison |

---

### Step 4 — Run tests

```bash
pytest tests/ -v
```

Expected: **all tests pass** (17 test cases covering environment, agents, and integration).

---

## 4. Environment Details

### State Space
Each job contributes 4 normalised features to the observation vector:

| Feature | Meaning |
|---|---|
| `remaining_time` | Next operation processing time / max_proc_time |
| `due_slack` | Remaining time until deadline (normalised) |
| `in_queue` | 1.0 if job is waiting, 0.0 otherwise |
| `urgency` | 1 − (slack / due_date) — high = close to deadline |

### Action Space
`Discrete(n_jobs)` — select which job to dispatch to the next free machine.  
Invalid actions (completed jobs) are masked at each step.

### Reward
```
R = -tardiness_penalty + utilisation_bonus [+ efficiency_bonus if done]
```
Balances all three KPIs from the paper: makespan, tardiness, machine utilisation.

---

## 5. Agents

| Agent | Algorithm | Paper ref |
|---|---|---|
| `QLearningAgent` | Tabular Q-Learning, ε-greedy | Table 3 \[72\]\[74\] |
| `DQNAgent` | Deep Q-Network, experience replay, target net | Table 3 \[117\] |
| `HeuristicAgent(SPT)` | Shortest Processing Time | Table 3 \[75\] |
| `HeuristicAgent(EDD)` | Earliest Due Date | Table 3 \[75\] |
| `HeuristicAgent(FIFO)` | First In First Out | Table 3 \[75\] |

---

## 6. Extending the Simulation

```python
# Larger problem
python src/train.py --jobs 12 --machines 5 --episodes 2000

# Reproducibility
python src/train.py --seed 123

# Custom agent: implement select_action(obs, mask), update(...), decay_epsilon()
# then pass it to run_episode() in train.py
```

---

## 7. Citation

```bibtex
@article{rahman2025automation,
  title   = {Enabling Intelligent Industrial Automation: A Review of Machine
             Learning Applications with Digital Twin and Edge AI Integration},
  author  = {Rahman, Mohammad Abidur and Shahrior, Md Farhan and
             Iqbal, Kamran and Abushaiba, Ali A.},
  journal = {Automation},
  volume  = {6},
  number  = {3},
  pages   = {37},
  year    = {2025},
  doi     = {10.3390/automation6030037}
}
```
