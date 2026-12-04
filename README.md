# Robotics Hypothesis Experiments (`Robotics-Hypothesis-Experiments`)

A robotics experimentation repository investigating **closed-loop proprioceptive self-calibration, tactile-reflex sensory-motor harnessing, physical failure boundaries, and edge policy distillation (SFT + GRPO)** in MuJoCo (`robosuite` and companion simulation harnesses).

---

## Architectural Thesis: Why Decoupled Reasoning + Reflexes Beats Brute-Force Training

Current embodied pipelines rely on either tabula-rasa RL ($10^5$–$10^7$ simulation steps and fragile per-task reward shaping) or end-to-end Vision-Language-Action (VLA) imitation ($10^3$–$10^5$ costly human teleoperation demonstrations that degrade under distribution shift). By pairing a frozen reasoning LLM (`nvidia/nemotron-3-ultra-550b-a55b`) with **online proprioceptive self-calibration** (`cm_per_unit_step`) and **task-agnostic peripheral reflexes** (`contact_force` telemetry + a $20\text{ Hz}$ per-step mid-chunk `SLIP_STOP` reflex), this architecture achieves millimeter-accurate manipulation and articulated contact control **zero-shot with zero training**:

| Paradigm | Data / RL Required | Shock Recovery | Core Bottleneck |
| :--- | :---: | :---: | :--- |
| **Tabula-Rasa RL** | $10^5$–$10^7$ sim steps | Low | Per-task reward shaping; brittle transfer |
| **End-to-End VLAs** *(OpenVLA, $\pi_0$)* | $10^3$–$10^5$ teleop demos | Brittle | Human teleop cost; replays blind chunks |
| **Ours (`550B` + Self-Cal + Reflex)** | **0 demos / 0 RL** | **`100%` (`Nudge` / `Drop`)** | Cloud API latency (`13.85 s`); needs continuous edge head |

---

## Core Hypothesis & Findings (`ladder_simulation_3`)

> **Falsifiable Claim:** Given structured 3D state telemetry, a frozen, pre-trained reasoning LLM—with zero RL training, zero teleoperation demonstrations, and zero weight updates—can act as a millimeter-accurate (`1–3 mm`), shock-recovering low-level chunked controller when grounded by **online proprioceptive self-calibration** (`cm_per_unit_step`), and can unlock articulated, spring-loaded contact manipulation (`Door`) when augmented with **wrist contact-force telemetry** and a **$20\text{ Hz}$ mid-chunk slip-stop reflex**, while exposing clear token-space bottlenecks during `3B` edge distillation.

### Summary of Experimental Results

| Phase / Regime | Task | Outcome | Key Quantitative & Behavioral Findings |
| :--- | :--- | :---: | :--- |
| **Phase 1: `Lift` 2×2 Ablation** *(Seeds 103–105)* | `protocol + selfcal` | **`3/3` (`100%`)** | Calibrated `~1.2 cm/step` gain (`1.22` vs. `1.231` true scale, `0.9%` error); `1` grasp attempt/ep; `1–2 mm` cube shift |
| **Phase 2: Multi-Stage `Stack`** *(Seeds 202–204)* | `protocol + selfcal` | **`3/3` (`100%`)** | `1` grasp attempt/ep; `1–3 mm` alignment; reversed wrong-way move (Seed 202) and compensated for `2.7 cm` edge grasp (Seed 204) |
| **Phase 3a: Surprise `Nudge`** *(Seeds 103–104)* | `protocol + selfcal` | **`2/2` (`100%`)** | Tracked `~3.4 cm` sideways cube shift at step 15 via updated `eef->cube` vector; grasped on attempt #1 |
| **Phase 3b: Surprise `Drop`** *(Seeds 103–104)* | `protocol + selfcal` | **`2/2` (`100%`)** | Detected mid-lift drop (`0.006 m` opening, `cube z` back to `0.821 m`), re-opened, tracked shifted/rotated cube, and re-grasped |
| **Verified Core Suite Total** | **`protocol + selfcal`** | **`10/10` (`100%`)** | Zero RL episodes, zero human demos, `1–3 mm` precision, and `100%` recovery across `Nudge` and `Drop` |
| **Phase 3c: `Slick` Boundary** *(Seed 103)* | `selfcal + reflex` | **`0/1`** *(Physics Limit)* | Severe friction reduction & mass increase (`0.02×` friction, `20×` mass); detected slip and re-aligned within `~1 mm` 3×, bounded by parallel-jaw normal force |
| **Phase 4a: Hinged `Door` Baseline** *(Seed 300, `v1–v7`)* | `selfcal` *(blind chunks)* | **`0/1`** *(Blind Drift)* | Rotated `handle_latch_rad` up to `+0.900 rad` (`v5`), but open-loop chunks slipped off the handle and drifted `16 cm` while pulling empty air |
| **Phase 4b: Hinged `Door` + Reflex** *(Seed 300)* | **`selfcal + reflex`** | **`1/1` (`100%`)** | **Full completion in `244` steps (`18` chunks)**; `contact_force` tracked latch load (`27.2 N -> 82.8 N`) and release (`7.5 N`); `0` table contacts; `13.85 s` median latency |
| **Phase 4c: `Door` Multi-Seed Stress** *(Seeds 301–302)* | `selfcal + reflex` | **`0/2*`** *(Budget-Capped)* | **Seed 301:** Hit `30`-chunk cap at step `230` (`0.041 m` grip, `48.2 N`). **Seed 302:** Displaced `door_center` (`y: -0.317 -> -0.258 m`) before hitting `48`-request quota cap at step `240` |
| **Stage 4A: `3B` Student SFT** | `Core / Lift` | **`0/6`** *(Numeric Drift)* | Achieved **`11×` inference speedup** (`~1.64 s` vs. `13.85 s`), but `2–5 mm` autoregressive text-token coordinate errors compounded into OOD states |
| **Stage 4B: `3B` Student GRPO** *(G=4)* | `Lift` & `Door` | **`0/25` & `0/5`** | Short-budget GRPO struggled with sparse, tightly coupled multi-phase reward horizons (`approach -> align -> grasp -> lift/unlatch`) |

*\*Runs terminated by step/chunk/API quota caps rather than catastrophic divergence (`1/3` or `33.3%` full completion across Seeds 300–302).*

---

## Key Insights & Architectural Findings

### 1. Proprioceptive Scale Grounding (`Lift` 2×2 Ablation, Seeds 103–105)

Comparing `plain`, `protocol`, `scale`, and `protocol + selfcal` on seeds `103–105` (with a nominal `~5 cm/step` prompt hint vs. a `~1.2 cm/step` realized gain) showed that online kinematic calibration is essential for consistent, low-error execution:

| Condition | Success | Mean Steps | Mean Calls | Table Contacts | Cube Shift | Behavioral Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`plain`** *(no rules, wrong `5 cm` scale)* | `2/3`* | `39.5` | `5.0` | `1` | `3–7 mm` | Adapts quickly on two seeds, but can combine approach/close/lift or close early in mid-air |
| **`protocol` only** *(rules, wrong `5 cm` scale)* | `2/3` | `135.5` | `12.7` | `0` | `0–6 mm` | Strict tolerances with uncalibrated step sizing slow convergence; Seed 104 hit the 20-call cap with `0` grasps |
| **`scale` only** *(no rules, true `1 cm` scale)* | `3/3` | `49.0` | `3.3` | `8` | `3–6 mm` | High call efficiency (`3.3` calls/ep), but higher table contact (`8` steps) without pre-grasp rules |
| **`protocol + selfcal`** *(rules + self-measured scale)* | **`3/3`** | **`48.7`** | **`5.3`** | **`4`** | **`1–2 mm`** | Combines fast calibration (`~1.22` estimate) with low table contact and `1–2 mm` cube displacement |

*\*In `plain`, Seed 105 stopped at step 73 (26-request cap) after an early mid-air close on chunk 4.*

### 2. Anatomy of the `Door` Breakthrough (`contact_force` + $20\text{ Hz}$ `SLIP_STOP`)

Augmenting `ep.run()` with two task-agnostic sensory-motor mechanisms unlocked articulated `Door` manipulation without task-specific planners or weight updates:

1. **$20\text{ Hz}$ (Per-Step) Mid-Chunk Slip-Stop Reflex:** When holding an object (`grip == +1`) after starting a chunk with `gripper_opening > 0.020 m`, an abrupt aperture collapse below `0.012 m` halts the chunk immediately and returns control to the LLM. On Seed 300, when an early grasp slipped at chunk 3 (`0.013 m`), the reflex prevented runaway air-pulling and enabled immediate re-opening (`0.045 m`) and re-grasping on chunk 4.
2. **Wrist Contact-Force Telemetry (`contact_force`):** Exposing resultant contact force ($\text{N}$) let the reasoning model monitor spring-loaded latch resistance climbing from `27.2 N` to `82.8 N` across chunks 2–12, recognize latch release when force dropped to `7.5 N` at chunk 15, and swing `door_center` cleanly from `(-0.189, -0.332, 1.100)` to `(-0.186, -0.255, 1.100)` by chunk 18 (`244` steps total).

### 3. Why Token-Space Distillation & RL Fail at `3B` Scale

While distilling teacher trajectories into a `3B` model delivers an **`11×` latency reduction** (`~1.64 s` vs. `13.85 s`), live closed-loop evaluation isolates three structural barriers:

- **Covariate Shift Under Autoregressive Execution:** Millimeter-level (`2–5 mm`) coordinate errors accumulate across sequential chunks into out-of-distribution states absent from offline SFT demonstrations (`0/6`).
- **Text-Token Numeric Bottleneck:** Emitting continuous Cartesian deltas and variable `repeat` horizons as decimal text tokens forces a compact language backbone to perform fine-grained spatial arithmetic through discrete token probabilities.
- **Sparse & Coupled Reward Horizons in GRPO:** Short-budget GRPO ($G = 4$) fails on `Lift` (`0/25`) and `Door` (`0/5`) because positive reward requires tightly coupled multi-phase execution (`approach -> align -> close gripper -> lift/unlatch`).

---

## Future Architecture & Sim-to-Real Roadmap

1. **Continuous 7D Action Heads Over Tokenized Floats:** Replace autoregressive JSON number generation with a lightweight continuous policy head predicting bounded 7D action vectors plus execution horizon in a single forward pass—eliminating token-level numeric drift and enabling continuous actor-critic RL (PPO/SAC).
2. **Hierarchical Separation of Reasoning & Reflexes:** Pair a compact VLM/LLM for high-level phase selection and online `cm_per_unit_step` calibration with a deterministic high-frequency local controller for trajectory tracking, impedance control, and slip-reflex recovery.
3. **Closed-Loop Sim-to-Real Iteration:** Scale vectorized simulation sweeps across randomized contact geometries and friction regimes, log structured failure tags on physical hardware runs, and feed hardware failure diagnostics back into targeted simulation domain randomization.

---

## Repository Structure

```text
Robot/
├── README.md
├── run.py
├── selftest.py
├── view_demo.py
├── grasp_sim.py
├── reference_outputs.json
├── requirements.txt
├── Robotics.pdf (The Research Paper)
├── results/
├── berry_simulation/
├── ladder_simulation/
├── ladder_simulation_phase2/
└── ladder_simulation_3/
    ├── ladder.py
    ├── ladder_selftest.py
    ├── nemotron_ladder.py
    ├── compare.py
    ├── render_replay.py
    ├── export_sft_dataset.py
    ├── sft_robot_control.jsonl
    ├── requirements.txt
    ├── results/
    └── experiments/
        ├── videos
        ├── 01_lift_2x2_ablation_seeds103-105/
        ├── 02_stack_selfcal_seeds202-204/
        ├── 03_disturbances_nudge_drop_slick/
        └── 04_door_opening/
            ├── v1/
            ├── v2_with_rpy/
            ├── V3/
            ├── V4/
            ├── v5_latch_threshold/
            ├── v6_lever_compliance/
            └── v7_single_phase_06rad/
```

---

## Quickstart (`ladder_simulation_3`)

```bash
cd ladder_simulation_3

# 1. Mock pipeline check (0 API calls)
python nemotron_ladder.py --mock --task Lift --episodes 1 --selfcal --seed0 103

# 2. Self-calibrated Lift and Stack runs
python nemotron_ladder.py --task Lift --episodes 3 --protocol --selfcal --seed0 103 --cap 25
python nemotron_ladder.py --task Stack --episodes 3 --protocol --selfcal --seed0 202 --cap 45

# 3. Dynamic perturbation tests (nudge, drop, slick)
python nemotron_ladder.py --task Lift --episodes 2 --protocol --selfcal --disturb drop --seed0 103 --cap 35

# 4. Aggregate & compare archived runs
python compare.py experiments/01_lift_2x2_ablation_seeds103-105

# 5. Export verified SUCCESS trajectories for Stage 4A SFT
python export_sft_dataset.py
```
