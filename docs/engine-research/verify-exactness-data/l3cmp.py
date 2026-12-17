import json, sys, os
d = "l3"
for b in ("full", "base"):
    try: plain = json.load(open(f"{d}/{b}-plain.json"))
    except Exception as e: print(b, "no plain", e); continue
    for m in ("mtp", "dflash2"):
        try: r = json.load(open(f"{d}/{b}-{m}.json"))
        except Exception as e: print(b, m, "missing"); continue
        for name in plain:
            a, c = plain[name]["tokens"], r[name]["tokens"]
            n = min(len(a), len(c)); div = next((i for i in range(n) if a[i] != c[i]), None)
            if div is None and len(a) != len(c): div = n
            print(f"{b:5s} {m:8s} {name:8s} tokens plain={len(a)} spec={len(c)} first_divergence={div} draft_n={r[name]['draft_n']} accepted={r[name]['draft_n_accepted']} tps_plain={plain[name]['predicted_per_second']:.2f} tps_spec={r[name]['predicted_per_second']:.2f}")
    # also build-to-build plain
a, c = None, None
try:
    pf, pb = json.load(open(f"{d}/full-plain.json")), json.load(open(f"{d}/base-plain.json"))
    for name in pf:
        a, c = pf[name]["tokens"], pb[name]["tokens"]
        n = min(len(a), len(c)); div = next((i for i in range(n) if a[i] != c[i]), None)
        print("plain full-vs-base", name, "first_divergence", div)
except Exception as e: print("cross", e)
