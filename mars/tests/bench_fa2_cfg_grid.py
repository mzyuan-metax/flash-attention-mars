"""Sweep all FA2-Mars fwd kernel configs (MHA_FWD_CFG) across the grid.

Runs in ONE process per config (env MHA_FWD_CFG read at dispatch time, so a
single process can't switch; the driver spawns per-config subprocesses).
Writes JSON lines: {"cfg": n, "D": d, "causal": c, "S": s, "tf": x, "maxdiff": x}
"""
import json, math, os, subprocess, sys, time

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_fa2_cfg_one.py")

def main():
    out = os.environ.get("OUT", "/home/test/fa2_cfg_sweep.jsonl")
    # per-head-dim valid configs (from flash_fwd_dispatch_template.h switches)
    cfgs = {64: [0, 1, 2, 3, 4], 128: [0, 1, 2, 3]}
    results = []
    for D, cfg_list in cfgs.items():
        for cfg in cfg_list:
            cmd = [sys.executable, SCRIPT, "--D", str(D), "--cfg", str(cfg)]
            env = dict(os.environ); env["MHA_FWD_CFG"] = str(cfg)
            print(f"=== D{D} cfg{cfg} ===", flush=True)
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
            print(p.stdout[-2000:], p.stderr[-500:], flush=True)
            for line in p.stdout.splitlines():
                if line.startswith("{\"cfg\""):
                    r = json.loads(line); results.append(r)
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print("wrote", out, len(results), "points", flush=True)

if __name__ == "__main__":
    main()
