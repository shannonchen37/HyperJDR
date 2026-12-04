import os, sys, shutil
import exp_ch4 as E
st = sys.argv[1]
out = os.path.join(E.ROOT, "results", "ch4", "m3_parts", st)
os.makedirs(out, exist_ok=True)
shutil.copy(os.path.join(E.ROOT, "results", "ch4", "m2.json"), os.path.join(out, "m2.json"))
E.SETTINGS = [st]
E.OUT = out
E.m3()
print("== m3 part", st, "done", flush=True)
