# Embodied LLM Control & Online Self-Calibration in Robosuite (`ladder_simulation_3`)

This repository investigates whether a **pre-trained, text-only LLM** (`nvidia/nemotron-3-ultra-550b-a55b:free`) can act directly as a continuous low-level controller for a 7-DOF Franka Panda arm in `robosuite`—with **zero reinforcement learning**, **zero teleoperation demonstrations**, and **zero weight updates**—by pairing pre-trained physical common sense with **1-step online scale self-calibration** (`cm_per_unit_step`), followed by **Step 4** distillation and simulation RL.

---

## Core Results at a Glance

| Phase / Task | Condition | Outcome | Key Quantitative Findings |
| :--- | :--- | :--- | :--- |
| **Phase 1: `Lift` 2×2 Ablation** *(Seeds 103–105)* | `protocol + selfcal` | **`3/3` (`100%`)** | Discovered hidden `1.2 cm/step` motor scale in 1 move (**`3%` median error**); `48.7` mean steps; **`1–2 mm`** unintended cube push. |
| **Phase 2: Multi-Stage `Stack`** *(Seeds 202–204)* | `protocol + selfcal` | **`3/3` (`100%`)** | Zero-shot 3D pick, transport, and placement within **`1–3 mm`**; recovered mid-episode from a `2.7 cm` off-center edge pinch on Seed 204. |
| **Phase 3a: Surprise `Nudge`** *(Seeds 103–104)* | `protocol + selfcal` | **`2/2` (`100%`)** | Cube secretly shifted **`3 cm` at step 15**; model tracked updated coordinates and grasped on attempt #1. |
| **Phase 3b: Surprise `Drop`** *(Seeds 103–104)* | `protocol + selfcal` | **`2/2` (`100%`)** | Cube slipped out mid-lift (`0.006 m` empty opening); model diagnosed the drop, re-opened, chased the rolling cube, and re-grasped. |
| **Verified Core Total** | **`protocol + selfcal`** | **`10/10` (`100%`)** | **Zero RL training or demos; 1–3 mm spatial precision + causal shock recovery.** |
| **Phase 3c: Surprise `Slick`** *(Seed 103)* | `protocol + selfcal` | **`0/1` (Hardware Limit)** | `0.02×` friction + `20×` mass (`1,000×` grip force required); model detected slip and re-aligned within `1 mm` 3×, blocked by parallel-jaw stall force. |
| **Phase 4: Hinged `Door`** *(Seed 300, `v1–v7`)* | `selfcal` | **`0/1` (Control Ceiling)** | Grasped handle and turned latch up to **`+0.900 rad` (`52°`)**, but stalled before `0.30 rad` hinge opening (`13–135 s` latency, coupled 3D rotations & slip loops). |

---

## Key Scientific Findings

### 1. Proprioceptive Blindness Was the Bottleneck (2×2 Ablation on `Lift`, Seeds 103–105)
Early LLM robot controllers fail not because they lack 3D spatial knowledge, but because they do not know how raw action magnitudes map to physical displacement. Intentionally seeding a false `5 cm/step` nominal scale (true scale `~1.2 cm/step`) across four conditions on identical seeds isolated the exact mechanism:

| Condition | Success | Mean Steps | Mean API Calls | Total Table Contacts | Cube Pushed | Behavior |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`plain`** *(no rules, wrong scale)* | `2/3`* | `39.5` | `5.0` | `1` | `3–7 mm` | Strong native prior, but Seed 105 rushed a combined approach+close+lift chunk and closed on empty air. |
| **`protocol` only** *(rules, wrong scale)* | `2/3` | `135.5` | `12.7` | `0` | `0–6 mm` | Over-cautious decay loop; Seed 104 timed out after 20 calls with `0` grasp attempts. |
| **`scale` only** *(no rules, true `1 cm` scale)* | `3/3` | `49.0` | `3.3` | `8` | `3–6 mm` | Fastest API efficiency (`3.3` calls/ep), but lacked pre-grasp alignment discipline (`8` table contacts). |
| **`protocol + selfcal`** *(rules + self-measured scale)* | **`3/3`** | **`48.7`** | **`5.3`** | **`4`** | **`1–2 mm`** | **Best precision & autonomy:** Measured scale live (`0.03` median relative error) with zero human scale hints. |

*\*Seed 105 in `plain` paused at step 73 due to request cap after missing an early mid-air close.*

### 2. Why `Door` (`v1–v7`) Defines the Exact Boundary of Text-Only Control
Across seven systematic iterations on `robosuite`'s `Door` task (`Door_hinge` range `[0.0, 0.4]` rad, handle displacement `[+0.032, +0.124, -0.117]` m when open), the LLM demonstrated clear physical reasoning—rotating its wrist horizontally, navigating around doorframe collisions, grasping the lever, and depressing `Door_latch_joint` to **`+0.900 rad` (`v5`)** and **`+0.669 rad` (`v6`)**. However, `Door` remained `0/1` (`TIME UP` at 300 steps) and was frozen at `v7` rather than over-patching prompts into a brittle prose state machine, establishing three concrete limits of zero-shot text control:
* **Coupled 3D Euler Rotations & Hinge Arc:** Holding a spring-loaded lever at a `~50°` tilt while simultaneously tracing a curved `(+x, +y, -z)` circular hinge arc in world-frame `[dx, dy, dz, drx, dry, drz]` coordinates causes parallel-jaw slips (`gripper opening` dropping to `0.002–0.004 m`).
* **Absence of Tactile / Force Feedback:** Without fingertip contact forces, slip detection relies solely on discrete post-chunk `gripper opening` snapshots, occasionally triggering open/close loops when `eef` drifts away from the handle.
* **Inference Latency:** Multi-ten-second turn latency (`13–135 s` per chunk on a 550B reasoning endpoint) prevents continuous high-frequency impedance compliance.

---

## Step 4 Architecture: SFT Warm-Start + Sim-RL

To bridge the gap between zero-shot physical common sense and real-time, full-DOF motor control:

### Stage 4A — Supervised Fine-Tuning (SFT) on Verified Rollouts
* Extract verified `(state -> {"cal": ..., "chunk": ...})` transitions from the `10/10` successful episodes (`Lift`, `Stack`, `Nudge`, `Drop`) using `export_sft_dataset.py` into compact JSONL format (omitting verbose chain-of-thought text to minimize token latency).
* Fine-tune a compact local student model (e.g., `Qwen2.5-3B` / `7B` via QLoRA) to establish a sub-second local baseline on solved tasks.

### Stage 4B — Simulation Reinforcement Learning (Sim-RL)
* Initialize from the Stage 4A SFT checkpoint and update weights directly in headless `robosuite` (`GRPO` / `PPO`) with dense physical rewards:
  * **Positive rewards:** `handle_latch_rad` unlatch progress, `door_hinge_rad` advancement past `0.30 rad`, and sustained handle engagement (`0.03–0.045 m` opening).
  * **Penalties:** Handle slips (`gripper opening < 0.015 m`), empty-air closes far from the handle, table contact, and malformed JSON.
* Apply domain randomization (hinge stiffness, latch resistance, object mass/friction) after stabilizing core control to generalize beyond single-seed setups.

---

## Repository Structure

```text
ladder_simulation_3/
├── ladder.py                     # Deterministic robosuite wrapper (Lift, Stack, Door + disturbances)
├── nemotron_ladder.py            # Chunked LLM controller, budget cap, resumable runner & self-calibration
├── compare.py                    # Multi-condition aggregation and comparison table generator
├── export_sft_dataset.py         # Stage 4A dataset exporter (verified SUCCESS runs -> compact JSONL)
├── experiments/
│   ├── 01_lift_2x2_ablation_seeds103-105/
│   ├── 02_stack_selfcal_seeds202-204/
│   ├── 03_disturbances_nudge_drop_slick/
│   └── 04_door_opening/          # Full v1–v7 progression logs
└── results/                      # Active scratchpad & API request counter
```

## Quickstart

```bash
# 1. Pipeline sanity check (scripted mock controller, 0 API calls)
python nemotron_ladder.py --mock --task Lift --episodes 1 --selfcal --seed0 103

# 2. Run self-calibrated LLM control on Lift or Stack (requires .env with OpenRouter/OpenAI-compatible key)
python nemotron_ladder.py --task Lift --episodes 3 --protocol --selfcal --seed0 103 --cap 25
python nemotron_ladder.py --task Stack --episodes 3 --protocol --selfcal --seed0 202 --cap 45

# 3. Compare archived experiment conditions
python compare.py experiments/01_lift_2x2_ablation_seeds103-105

# 4. Export verified SUCCESS trajectories for Stage 4A SFT
python export_sft_dataset.py
```
