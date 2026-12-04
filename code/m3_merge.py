import os, json
import exp_ch4 as E
base = os.path.join(E.ROOT, "results", "ch4")
rows = []
for st in ["none", "low", "medium", "high"]:
    rows += json.load(open(os.path.join(base, "m3_parts", st, "m3.json")))
E.save_json(rows, os.path.join(base, "m3.json"))
print("== m3 merged", len(rows), "rows", flush=True)
