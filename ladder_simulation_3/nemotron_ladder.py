"""
nemotron_ladder.py -- Nemotron (via OpenRouter) controls a Franka Panda in robosuite's standard LIFT task by producing ACTION CHUNKS directly.
No learned policy sits between the model and the arm: it sees numbers (end-effector pose, gripper opening, cube pose, contacts) and outputs raw
action vectors; the simulator's built-in arm controller turns end-effector deltas into motion (level L2) or joint deltas (level L1).

  python nemotron_ladder.py --mock --episodes 3        pipeline test with a SCRIPTED fake (NOT an LLM), no API calls
  python nemotron_ladder.py --episodes 3               real run (uses .env; request cap enforced in code; resumable across days)
Options: --level L2|L1   --honest-scale (tell the model the real action scale)   --no-hints   --cap 45   --seed0 100
Per episode it records: success, steps, chunks (= model calls), grasp attempts, table-contact steps, cube-pushed distance, invalid replies, latency.
The API key is never printed or logged.
"""
import os, sys, re, json, time, argparse, math
import numpy as np
import ladder as Lm

MAX_STEPS_PER_CHUNK = 30
SYSTEM = "You are a robot-control expert. Reply with ONLY one JSON object and no other text. Keep any thinking very short."
TASK = {
"L2": """You control a Franka Panda robot arm in a physics simulator (robosuite 'Lift' task). GOAL: grasp the cube on the table and lift it at least 4 cm. You act by sending ACTION CHUNKS and after each chunk you receive the new state, so you can correct yourself.

Each action is [dx, dy, dz, drx, dry, drz, grip], numbers in [-1, 1], applied for `repeat` simulation steps (20 steps = 1 second).
- dx, dy, dz command end-effector translation in the world frame (x forward, y left, z up). Nominal scale: {SCALE}.
- drx, dry, drz rotate the gripper; use 0 unless you need them.
- grip: -1 = open, +1 = close.
A chunk is a list of entries [dx, dy, dz, drx, dry, drz, grip, repeat] (repeat = integer 1-30). Total steps in one chunk must be at most 30.

State you receive: eef = position of the point between the fingertips; gripper opening (m); cube position and yaw; eef->cube vector; how far the cube has been lifted; number of grasp attempts; table-contact steps (fingertips touching the table: avoid). You have at most 300 steps in total.
{HINTS}{PROTOCOL}
Reply with ONLY JSON: {{"chunk": [[dx, dy, dz, 0, 0, 0, grip, repeat], ...], "reason": "one short sentence"}}""",
"L1": """You control a Franka Panda robot arm (7 joints) in a physics simulator (robosuite 'Lift' task). GOAL: grasp the cube on the table and lift it at least 4 cm. You act by sending ACTION CHUNKS and after each chunk you receive the new state.

Each action is [q1, q2, q3, q4, q5, q6, q7, grip], numbers in [-1, 1], applied for `repeat` simulation steps (20 steps = 1 second). q1..q7 command joint-angle changes. Nominal scale: {SCALE}. grip: -1 = open, +1 = close.
A chunk is a list of entries [q1..q7, grip, repeat] (repeat = integer 1-30). Total steps in one chunk must be at most 30.
State you receive: eef position, gripper opening, cube position/yaw, eef->cube vector, lift height, grasp attempts, table-contact steps (fingertips touching the table: avoid), joint angles and velocities. At most 300 steps in total.
{HINTS}{PROTOCOL}
Reply with ONLY JSON: {{"chunk": [[q1, q2, q3, q4, q5, q6, q7, grip, repeat], ...], "reason": "one short sentence"}}"""}
STACK_L2 = """You control a Franka Panda robot arm in a physics simulator (robosuite 'Stack' task). GOAL: pick up cube A (red) and place it on top of cube B (green) so that it rests there, then release it (open the gripper) and leave it. You act by sending ACTION CHUNKS and after each chunk you receive the new state, so you can correct yourself.

Each action is [dx, dy, dz, drx, dry, drz, grip], numbers in [-1, 1], applied for `repeat` simulation steps (20 steps = 1 second).
- dx, dy, dz command end-effector translation in the world frame (x forward, y left, z up). Nominal scale: {SCALE}.
- drx, dry, drz rotate the gripper; use 0 unless you need them.
- grip: -1 = open, +1 = close.
A chunk is a list of entries [dx, dy, dz, drx, dry, drz, grip, repeat] (repeat = integer 1-30). Total steps in one chunk must be at most 30.

State you receive: eef = position of the point between the fingertips; gripper opening (m); cube A position and yaw; cube B position; eef->cubeA and cubeA->cubeB vectors; number of grasp attempts; table-contact steps (fingertips touching the table: avoid). You have at most 300 steps in total.
{HINTS}{PROTOCOL}
Reply with ONLY JSON: {{"chunk": [[dx, dy, dz, 0, 0, 0, grip, repeat], ...], "reason": "one short sentence"}}"""

DOOR_L2 = """You control a Franka Panda robot arm in a physics simulator (robosuite 'Door' task). GOAL: open the hinged door by unlatching/turning its handle and pulling the door open past ~0.30 rad (~17 deg). You act by sending ACTION CHUNKS and after each chunk you receive the new state, so you can correct yourself.

Context & Object Affordance:
- Your gripper starts pointing straight down (rpy ≈ (180, 0, 0)), with fingertips extending ~10 cm forward from `eef` along the gripper's pointing axis. Rotate the wrist (`drx`/`dry`) so the fingers point horizontally toward the door (`-y`) before approaching the handle.
- The door hinge is on the left edge (opposite the handle side of `door_center`). The handle is a horizontal lever (~3-4 cm thick): depressing/rotating it downward in the positive direction (`handle_latch_rad` reaching ~+0.5 to +0.7 rad) disengages the latch so you can pull the door along a circular arc toward you (`+y` and `+x`, with light `-z` pressure).
- Single-phase chunks & grasp discipline: NEVER combine opening (`grip = -1`), closing (`grip = +1`), and pulling in the same chunk. First align within 1 cm of the handle with `grip = -1`; next send a dedicated close chunk (`grip = +1`, 10 steps); once `gripper opening` is ~0.03-0.045 m and `handle_latch_rad` is positive (~+0.5 rad or higher), keep `grip = +1` and pull gently along `+y / +x` (do NOT re-open while holding a turned latch). Only re-open (`grip = -1`) if `gripper opening` drops below `0.015 m` (slipped/empty).

Each action is [dx, dy, dz, drx, dry, drz, grip], numbers in [-1, 1], applied for `repeat` simulation steps (20 steps = 1 second).
- dx, dy, dz command end-effector translation in the world frame (x forward, y left, z up). Nominal scale: {SCALE}.
- drx, dry, drz rotate the gripper around world x, y, z axes (1.0 is about 0.1 rad per step); use non-zero values if you need to orient the gripper or turn a handle.
- grip: -1 = open, +1 = close.
A chunk is a list of entries [dx, dy, dz, drx, dry, drz, grip, repeat] (repeat = integer 1-30). Total steps in one chunk must be at most 30.

State you receive: eef = position of the point between the fingertips (plus rpy orientation in degrees); gripper opening (m); door_center position; handle position; eef->handle vector; handle_latch_rad (how far the handle latch is turned); door_hinge_rad (how wide the door is open); grasp attempts; table-contact steps. You have at most 300 steps in total.
{HINTS}{PROTOCOL}
Reply with ONLY JSON: {{"chunk": [[dx, dy, dz, drx, dry, drz, grip, repeat], ...], "reason": "one short sentence"}}"""


HINTS_STACK = "Hints: the cubes are about 4 cm wide and the open gripper about 8 cm; close only when the fingertips are at cube A's height and centred on it; keep closing for about 10 steps; lift before moving sideways; when cube A sits on cube B its centre is about 4.3 cm above cube B's centre (cubeA->cubeB dz about -0.043); align cube A over cube B within about 5 mm in x and y before lowering and releasing."
PROTOCOL_STACK = ("\nProtocol (follow it strictly): (1) APPROACH cube A with grip = -1 and no closing; check eef->cubeA after each chunk. (2) When |dx|,|dy| < 0.01 and the fingertips are at cube A's height, send a chunk that ONLY closes (grip = +1, 10 steps). "
                  "(3) If the opening is about 0.04-0.06 the cube is held: LIFT straight up about 8 cm (grip = +1). (4) CARRY it in x/y over cube B (grip = +1, no downward motion). (5) FINE-ALIGN until |cubeA->cubeB dx| and |dy| are both < 0.005. "
                  "(6) DESCEND until cubeA->cubeB dz is about -0.045. (7) RELEASE with a chunk that ONLY opens (grip = -1, 8 steps), then (8) move up. Movements started from rest realise only about 0.5 cm per step per unit, and motion carries over into the next chunk (expect 1-2 cm overshoot): use short corrective chunks.")
SCALE = {"L2": ("1.0 is about 5 cm per step in each translation axis (the controller may realise less: calibrate from the feedback)", "1.0 is about 1 cm per step (measured)"),
         "L1": ("1.0 is about 0.05 rad per step (the arm may realise less: calibrate from the feedback)", "1.0 is about 0.008 rad per step (measured)")}
PROTOCOL = ("\nProtocol (follow it strictly): (1) APPROACH chunks keep grip = -1 and contain NO closing; after each one, compare eef->cube with your intent and correct it. "
            "(2) Only when |dx|<0.01, |dy|<0.01 and the cube is within 1 cm of the fingertip height, send a chunk that ONLY closes (grip = +1, no motion, 10 steps). "
            "(3) If the gripper opening is then about 0.04-0.06 the cube is grasped: send a chunk that lifts with grip = +1. (4) If the opening is below 0.02 you closed on nothing: open (grip = -1, no motion, 5 steps), re-approach, and do not repeat the same chunk. "
            "Never put an approach move, a close and a lift in the same chunk.")
HINTS = "Hints: the cube is about 4 cm wide and the open gripper about 8 cm; close only when the fingertips are at the cube's height and centred on it; keep closing for about 10 steps before lifting."

# ------------------------------------------------------------ plumbing
def load_env(path=".env"):
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
class Budget:
    def __init__(self, cap): os.makedirs("results", exist_ok=True); self.f = "results/request_count_ladder.json"; self.cap = cap; self.n = json.load(open(self.f)) if os.path.exists(self.f) else 0
    def spend(self):
        if self.n >= self.cap: raise SystemExit(f"Request cap {self.cap} reached; progress is saved, rerun later to resume. (Delete {self.f} to reset.)")
        self.n += 1; json.dump(self.n, open(self.f, "w"))
def _candidates(txt):
    txt = txt or ""; out = []
    try: out.append(json.loads(txt))
    except Exception: pass
    for blk in re.findall(r"```(?:json)?\s*(.*?)```", txt, flags=re.S):
        try: out.append(json.loads(blk))
        except Exception: pass
    depth, st = 0, None
    for i, ch in enumerate(txt):
        if ch == "{":
            if depth == 0: st = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and st is not None:
                try: out.append(json.loads(txt[st:i + 1]))
                except Exception: pass
    return [c for c in reversed(out) if isinstance(c, dict)]
def parse_chunk(txt, level):
    """-> (chunk|None, reason, problem). Validates entry length, clips actions to [-1,1], caps repeats, caps total steps."""
    need = 8 if level == "L2" else 9; problem = "no JSON object with a 'chunk' list found"
    for c in _candidates(txt):
        ch = c.get("chunk")
        if not isinstance(ch, list) or not ch: continue
        out, total = [], 0
        for e in ch:
            try:
                e = [float(x) for x in e]
                if len(e) == need - 1: e = e[:-1] + [e[-1]]
                if len(e) != need: raise ValueError
                n = int(max(1, min(round(e[-1]), MAX_STEPS_PER_CHUNK))); n = min(n, MAX_STEPS_PER_CHUNK - total)
                if n <= 0: break
                out.append([float(np.clip(x, -1, 1)) for x in e[:-1]] + [n]); total += n
            except Exception: problem = f"each entry must be a list of exactly {need} numbers"; out = None; break
        if out: return out, str(c.get("reason", ""))[:200], ""
    return None, "", problem
def call_llm(bud, messages, temperature):
    import requests
    for attempt in range(3):
        bud.spend(); t0 = time.time()
        body = {"model": os.environ["LLM_MODEL"], "messages": messages, "temperature": temperature, "max_tokens": 12000}
        if not os.environ.get("NO_JSON_MODE"): body["response_format"] = {"type": "json_object"}
        try: r = requests.post(os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions", timeout=300, headers={"Authorization": "Bearer " + os.environ["LLM_API_KEY"], "Content-Type": "application/json"}, json=body)
        except Exception as e: print("   network error:", type(e).__name__); time.sleep(3); continue
        if r.status_code == 429: print("   rate-limited; waiting 20 s"); time.sleep(20); continue
        if r.status_code == 400 and "response_format" in r.text and not os.environ.get("NO_JSON_MODE"): print("   model rejects JSON mode -> retrying without it"); os.environ["NO_JSON_MODE"] = "1"; continue
        if r.status_code != 200: print("   HTTP", r.status_code, r.text[:160].replace(os.environ["LLM_API_KEY"], "***")); time.sleep(3); continue
        ch = r.json()["choices"][0]; msg = ch["message"]; txt = msg.get("content") or ""
        if not _candidates(txt): txt += "\n" + (msg.get("reasoning") or "")
        return txt, time.time() - t0
    return "", 0.0
def mock_chunk(ep, level):
    """SCRIPTED stand-in (NOT an LLM): proportional chunk controller, used only to test the pipeline."""
    if ep.task == "Door":
        h = ep.obs.get("handle_pos", ep.obs["robot0_eef_pos"])
        d = h - ep.obs["robot0_eef_pos"]
        v = lambda x: float(np.clip(x / 0.0105, -1, 1))
        return [[v(d[0]) * .8, v(d[1]) * .8, v(d[2]) * .8, 0, 0, 0, -1, 5]]
    o = ep.obs; e = o["robot0_eef_pos"]; c = o["cube_pos"]; d = c - e; v = lambda x: float(np.clip(x / 0.0105, -1, 1))
    if ep.attempts == 0 and (np.linalg.norm(d[:2]) > 0.006 or abs(d[2] + 0.0) > 0.012 and e[2] > c[2] + 0.02):
        z = c[2] + 0.12 if np.linalg.norm(d[:2]) > 0.01 and e[2] < c[2] + 0.1 else c[2] + 0.005
        tgt = np.array([c[0], c[1], z]) - e; return [[v(tgt[0]) * .8, v(tgt[1]) * .8, v(tgt[2]) * .8, 0, 0, 0, -1, 2]]
    if ep.attempts == 0: return [[0, 0, 0, 0, 0, 0, 1, 10]]
    return [[0, 0, 1.0, 0, 0, 0, 1, 8]]
def mock_chunk_stack(ep):
    """SCRIPTED stand-in (NOT an LLM) for Stack: staged proportional controller, used only to test the pipeline."""
    o = ep.obs; e = o["robot0_eef_pos"]; A = o["cubeA_pos"]; B = o["cubeB_pos"]; ph = getattr(ep, "mphase", 0)
    def mv(t, g, tol=0.008):
        d = np.array(t) - e; return None if np.linalg.norm(d) < tol else [[*(np.clip(d / 0.0105, -1, 1) * 0.8), 0, 0, 0, g, 2]]
    while True:
        if ph == 0: c = mv([A[0], A[1], A[2] + 0.12], -1, 0.01) if np.linalg.norm(A[:2] - e[:2]) > 0.012 or e[2] > A[2] + 0.1 else None
        if ph == 0 and c is None: ph = 1
        if ph == 1:
            c = mv([A[0], A[1], A[2] + 0.005], -1, 0.006)
            if c is None: ph = 2
        if ph == 2: ep.mphase = 3; return [[0, 0, 0, 0, 0, 0, 1, 12]]
        if ph == 3:
            c = mv([A[0], A[1], A[2] + 0.14], 1, 0.012) if A[2] < B[2] + 0.1 else None
            if c is None: ph = 4
        if ph == 4:
            c = mv([B[0] + (e[0] - A[0]), B[1] + (e[1] - A[1]), B[2] + 0.14 + (e[2] - A[2])], 1, 0.01)
            if c is None: ph = 5
        if ph == 5:
            c = mv([B[0] + (e[0] - A[0]), B[1] + (e[1] - A[1]), B[2] + 0.043 + (e[2] - A[2]) + 0.004], 1, 0.006)
            if c is None: ph = 6
        if ph == 6: ep.mphase = 7; return [[0, 0, 0, 0, 0, 0, -1, 10]]
        if ph == 7: return [[0, 0, 0.8, 0, 0, 0, -1, 6]]
        ep.mphase = ph
        if c is not None: return c
SELFCAL = (
    "\nCalibration & Feedback (mandatory): the nominal scale above may be wrong. After EVERY chunk, recompute cm_per_unit_step from the exact before/after eef displacement for THAT chunk (do NOT copy an old number; use null if no translation was commanded). "
    "If realised displacement is near 0 despite a non-zero command, something is physically blocking the gripper or orientation—diagnose the obstruction/angle and adjust instead of repeating the same move. "
    "If gripper opening is < 0.01 m after closing, you missed the grasp—re-open before trying again. "
    'Your JSON must have the form {"calibration": {"cm_per_unit_step": <number or null>}, "chunk": [...], "reason": "..."}, where cm_per_unit_step = (realised eef displacement along the commanded direction, in cm) / (action value x number of steps) for the chunk you just executed (null before the first chunk). '
    "Then size your next actions with your latest estimate: action = desired displacement in cm / (cm_per_unit_step x steps)."
)
def realised_scale(before, after, chunk):
    """harness-side TRUTH (never shown to the model): realised cm per (unit action x step) along the commanded direction"""
    cmd = np.zeros(3)
    for e in chunk: cmd += np.array(e[:3]) * int(e[-1])
    n = float(cmd @ cmd)
    return None if n < 1e-6 else float(((np.array(after) - np.array(before)) * 100) @ cmd / n)
def extract_scale(txt):
    for c in _candidates(txt):
        cal = c.get("calibration")
        if isinstance(cal, dict):
            try: return None if cal.get("cm_per_unit_step") is None else float(cal["cm_per_unit_step"])
            except Exception: return None
    return None
DIST = {
    "nudge": dict(nudge=True, nudge_step=15, nudge_cm=3.0),
    "drop": dict(drop=True, drop_h=0.012),
    "slick": dict(friction=0.02, mass=20),
    "space": dict(gravity=-1.62),                                       # Lunar 0.16g low-gravity inertia
    "construction": dict(mass=8.0, gain=0.5),                           # 8x heavy payload + 50% actuator sag
    "agri": dict(nudge=True, nudge_step=12, nudge_cm=3.0, friction=0.35), # Windy sway + 0.35x fruit skin friction
}

def disturb_of(a):
    d = {}
    for k in [x for x in (a.disturb or "").split(",") if x]: d.update(DIST[k])
    return d
def tag_of(a):
    parts = [n for n, f in (("protocol", a.protocol), ("scale", a.honest_scale), ("selfcal", a.selfcal), ("vision", getattr(a, "vision", False)), ("nohints", a.no_hints)) if f] + [x for x in (a.disturb or "").split(",") if x]
    return "+".join(parts) or "plain"

def run(a, bud):
    tag = tag_of(a)
    maxc = a.max_chunks or ((30 if a.task in ("Stack", "Door") else 20) if a.level == "L2" else 40)
    env = Lm.make(a.level, task=a.task, vision=getattr(a, "vision", False))

    base = DOOR_L2 if a.task == "Door" else (STACK_L2 if a.task == "Stack" else TASK[a.level])
    proto = "" if a.task == "Door" else ((PROTOCOL_STACK if a.task == "Stack" else PROTOCOL) if a.protocol else "")
    hints = "" if (a.no_hints or a.task == "Door") else (HINTS_STACK if a.task == "Stack" else HINTS)
    task = base.format(SCALE=SCALE[a.level][1 if a.honest_scale else 0], HINTS=hints, PROTOCOL=proto + (SELFCAL if a.selfcal else ""))
    print(f"\n##### condition: {tag} | task {a.task} | level {a.level} | " + ("MOCK (scripted, NOT an LLM)" if a.mock else "model " + os.environ["LLM_MODEL"]) + f" | requests used so far {bud.n}/{bud.cap}")
    rows = []
    for k in range(a.episodes):
        seed = a.seed0 + k; f = f"results/{'mock_' if a.mock else ''}{a.task}_{a.level}_{tag}_seed{seed}.json"
        S = json.load(open(f)) if os.path.exists(f) else dict(task=a.task, condition=tag, seed=seed, chunks=[], messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}], invalid=0, latency=[], done=False, calib=[], last_true=None)
        S.setdefault("disturb", disturb_of(a)); ep = Lm.Ep(env, seed, S["chunks"], a.task, S["disturb"], vision=getattr(a, "vision", False))

        if S["done"]: rows.append((S, ep)); print(f"seed {seed}: already finished ({Lm.tag(ep)})"); continue
        print(f"=== episode seed {seed} ===")
        if not S["chunks"]: S["messages"].append({"role": "user", "content": "Initial state: " + ep.text(a.level) + "\nGive your first chunk."})
        while ep.succ_step is None and ep.t < Lm.HORIZON and len(S["chunks"]) < maxc:
            if a.mock:
                chunk, why = (mock_chunk_stack(ep) if a.task == "Stack" else mock_chunk(ep, a.level)), "mock"
                txt = json.dumps(dict(calibration=dict(cm_per_unit_step=S["last_true"]), chunk=chunk) if a.selfcal else dict(chunk=chunk))
            else:
                chunk = None; msgs = list(S["messages"])
                for attempt in range(2):
                    txt, lat = call_llm(bud, msgs, a.temperature); S["latency"].append(round(lat, 1)); chunk, why, prob = parse_chunk(txt, a.level)
                    if chunk: break
                    S["invalid"] += 1; msgs += [{"role": "assistant", "content": (txt or "")[:300]}, {"role": "user", "content": f"Unusable reply ({prob}). Reply with ONLY the JSON object."}]
                if not chunk: print("   no usable chunk after retry; episode abandoned"); break
            if a.selfcal and S["last_true"] is not None:
                est = extract_scale(txt); S["calib"].append(dict(chunk=len(S["chunks"]), model_estimate=est, true=round(S["last_true"], 3)))
            before = ep.obs["robot0_eef_pos"].copy(); S["messages"].append({"role": "assistant", "content": txt if a.selfcal else json.dumps(dict(chunk=chunk))}); ep.run(chunk); S["chunks"].append(chunk)
            S["last_true"] = realised_scale(before, ep.obs["robot0_eef_pos"], chunk) if a.level == "L2" else None
            state = ep.text(a.level); print(f"   chunk {len(S['chunks'])}: {sum(int(e[-1]) for e in chunk)} steps | {state[:150]}")
            S["messages"].append({"role": "user", "content": "New state: " + state + ("\nThe task is complete: SUCCESS." if ep.succ_step else "\nGive your next chunk.")})
            json.dump(S, open(f, "w"))
        S["done"] = True; json.dump(S, open(f, "w")); rows.append((S, ep)); print(f"   -> {Lm.tag(ep)} after {ep.t} steps")
    ok = [e.succ_step is not None for S, e in rows]
    errs = [abs(c["model_estimate"] - c["true"]) / abs(c["true"]) for S, e in rows for c in S.get("calib", []) if c["model_estimate"] is not None and abs(c["true"]) > 0.05]
    summ = dict(condition=tag, model="mock" if a.mock else os.environ["LLM_MODEL"], task=a.task, level=a.level, episodes=len(rows), success=f"{sum(ok)}/{len(rows)}",
                chunks_per_episode=[len(S["chunks"]) for S, e in rows], steps=[e.t for S, e in rows], grasp_attempts=[e.attempts for S, e in rows], table_contact_steps=[e.table for S, e in rows],
                cube_pushed_m=[round(e.shift, 3) for S, e in rows], invalid_replies=[S["invalid"] for S, e in rows], median_latency_s=float(np.median([x for S, e in rows for x in S["latency"]] or [0])), requests_used=bud.n)
    if a.selfcal: summ["self_calibration"] = dict(estimates_scored=len(errs), median_abs_rel_error=(round(float(np.median(errs)), 3) if errs else None),
                                                   estimates_missing=sum(1 for S, e in rows for c in S.get("calib", []) if c["model_estimate"] is None))
    json.dump(summ, open(f"results/summary_{'mock_' if a.mock else ''}{a.task}_{a.level}_{tag}.json", "w"), indent=1); print("==== SUMMARY (" + tag + ") ====\n" + json.dumps(summ, indent=1))
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true"); ap.add_argument("--level", default="L2", choices=["L2", "L1"]); ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--task", default="Lift", choices=["Lift", "Stack", "Door"]); ap.add_argument("--seed0", type=int, default=None); ap.add_argument("--cap", type=int, default=45); ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--honest-scale", action="store_true", help="tell the model the true action scale (1 cm per unit step)"); ap.add_argument("--protocol", action="store_true", help="add the explicit approach/close/lift protocol")

    ap.add_argument("--selfcal", action="store_true", help="make the model estimate the scale itself from the observed motion (the nominal 5 cm figure stays wrong)")
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--disturb", default="", help="SURPRISES the model is not told about, comma list: nudge (cube moved 3 cm at step 15), drop (cube slips out just after lifting), slick (friction x0.02, cube 20x heavier)"); ap.add_argument("--no-hints", action="store_true"); ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--sweep", default="", help="comma list of conditions run in order on the SAME seeds, e.g. protocol,scale,protocol+scale,protocol+selfcal  (plain = no flags)")
    a = ap.parse_args(); load_env()
    if not a.mock:
        for k in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
            if not os.environ.get(k): sys.exit(f"Missing {k}. Copy .env.example to .env and fill it in.")
    a.seed0 = a.seed0 if a.seed0 is not None else (300 if a.task == "Door" else (200 if a.task == "Stack" else 100)); bud = Budget(a.cap)
    for cond in (a.sweep.split(",") if a.sweep else [None]):
        if cond is not None:
            parts = set(cond.strip().split("+")) - {"plain"}; a.protocol = "protocol" in parts; a.honest_scale = "scale" in parts; a.selfcal = "selfcal" in parts; a.no_hints = "nohints" in parts; a.disturb = ",".join(p for p in ("nudge", "drop", "slick") if p in parts)
        if a.selfcal and a.honest_scale: sys.exit("--selfcal and --honest-scale contradict each other")
        run(a, bud)
