"""compare.py -- rebuilds the metrics of EVERY saved run by deterministic replay, groups them by task and condition (read from the prompt, so legacy file names work),
and prints one table. Usage: python compare.py [results_dir]"""
import os, sys, json, glob, numpy as np
import ladder as Lm
d = sys.argv[1] if len(sys.argv) > 1 else "results"
def cond_of(S):
    if S.get("condition"): return S["condition"]
    p = S["messages"][1]["content"]; parts = []
    if "Protocol (follow it strictly)" in p: parts.append("protocol")
    if "(measured)" in p: parts.append("scale")
    if "Calibration (mandatory)" in p: parts.append("selfcal")
    if "Hints:" not in p: parts.append("nohints")
    return "+".join(parts) or "plain"
envs, rows = {}, []
for f in sorted(glob.glob(os.path.join(d, "*.json"))):
    if "summary" in f or "request_count" in f or os.path.basename(f).startswith("mock_"): continue
    S = json.load(open(f))
    if "chunks" not in S or "messages" not in S: continue
    task = S.get("task", "Lift"); env = envs.setdefault(task, Lm.make("L2", task=task)); ep = Lm.Ep(env, S["seed"], S["chunks"], task, S.get("disturb"))
    rows.append(dict(task=task, cond=cond_of(S), seed=S["seed"], ok=ep.succ_step is not None, steps=ep.t, chunks=len(S["chunks"]), att=ep.attempts, tab=ep.table, push=ep.shift * 100, done=S.get("done", True)))
print(f"{'task':6s} {'condition':18s} {'seed':>4s} {'result':8s} {'steps':>5s} {'calls':>5s} {'grasps':>6s} {'table':>5s} {'pushed cm':>9s}")
for r in sorted(rows, key=lambda r: (r["task"], r["cond"], r["seed"])):
    print(f"{r['task']:6s} {r['cond']:18s} {r['seed']:4d} {('SUCCESS' if r['ok'] else ('FAIL' if r['done'] else 'UNFINISHED')):8s} {r['steps']:5d} {r['chunks']:5d} {r['att']:6d} {r['tab']:5d} {r['push']:9.1f}")
print("\nAGGREGATES (finished episodes)")
for key in sorted({(r["task"], r["cond"]) for r in rows}):
    g = [r for r in rows if (r["task"], r["cond"]) == key and r["done"]]; s = [r for r in g if r["ok"]]
    if g: print(f"{key[0]:6s} {key[1]:18s} n={len(g)} success {len(s)}/{len(g)} | mean steps (successes) {np.mean([r['steps'] for r in s]) if s else float('nan'):6.1f} | mean calls {np.mean([r['chunks'] for r in g]):5.1f} | grasps {sum(r['att'] for r in g)} | table-contact steps {sum(r['tab'] for r in g)}")
