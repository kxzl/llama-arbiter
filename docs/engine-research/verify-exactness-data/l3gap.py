import json, math
d = "l3"
def div(a, c):
    n = min(len(a), len(c)); return next((i for i in range(n) if a[i] != c[i]), None)
print("== spec vs plain on the same build: first divergence and plain top-2 gap there")
for b in ("full", "base"):
    plain = json.load(open(f"{d}/{b}-plain.json")); pp = json.load(open(f"{d}/{b}-plainprobs.json"))
    for name in plain:
        same = plain[name]["tokens"] == pp[name]["tokens"]
        for m in ("mtp", "dflash2"):
            r = json.load(open(f"{d}/{b}-{m}.json"))
            i = div(plain[name]["tokens"], r[name]["tokens"])
            if i is None: print(f"{b} {m:8s} {name:8s} identical (128 tokens); plain-rerun-with-probs identical={same}"); continue
            tp = pp[name]["probs"][i]["top_logprobs"]
            p1 = math.exp(tp[0]["logprob"]); p2 = math.exp(tp[1]["logprob"]) if len(tp) > 1 else 0
            tok_spec = r[name]["tokens"][i]
            print(f"{b} {m:8s} {name:8s} diverges at token {i}: plain picks {tp[0]['token']!r} p={p1:.3f}, 2nd {tp[1]['token']!r} p={p2:.3f}, gap={p1-p2:.3f} (logit gap {math.log(p1/p2):.3f}); spec token id {tok_spec} == plain 2nd? {tok_spec == tp[1]['id']}; plain-rerun-with-probs identical={same}")
print("== Qwen3-0.6B Q8_0 dense, plain vs n-gram speculation")
a = json.load(open(f"{d}/q06-plain.json")); c = json.load(open(f"{d}/q06-ngram.json"))
for name in a:
    print(name, "first_divergence", div(a[name]["tokens"], c[name]["tokens"]), "len", len(a[name]["tokens"]), len(c[name]["tokens"]), "draft_n", c[name]["draft_n"], "accepted", c[name]["draft_n_accepted"])
