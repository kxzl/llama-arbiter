import json, subprocess, sys, time, urllib.request, os, signal
build, mode, outp = sys.argv[1], sys.argv[2], sys.argv[3]
npred = int(sys.argv[4]) if len(sys.argv) > 4 else 128
M = os.environ.get("MODEL", "models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf")
PROBS = int(os.environ.get("PROBS", "0"))
DF = "models/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
PORT = 18391
srv = f"llama-{build}/build/bin/llama-server"
cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=29G", "-p", "MemorySwapMax=0", "nice", "-n", "19", srv,
       "--model", M, "-ngl", "0", "--threads", "6", "-c", "4096", "--parallel", "1", "--no-warmup", "--host", "127.0.0.1", "--port", str(PORT),
       "--temp", "0", "--top-k", "1", "--cache-ram", "0"]
if mode == "mtp": cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
elif mode == "ngram": cmd += ["--spec-type", "ngram-simple", "--spec-draft-n-max", "4"]
elif mode == "dflash2": cmd += ["--spec-type", "draft-dflash2", "--spec-draft-model", DF, "--spec-draft-n-max", "3"]
log = open(outp + ".server.log", "w")
p = subprocess.Popen(cmd, stdout=log, stderr=log)
prompts = {
 "code": open("code.txt").read().split("class LRUCache")[0] + "class LRUCache:\n    def __init__(self, capacity):\n",
 "prose": "The lighthouse keeper climbed the spiral stairs every evening, counting the steps as his father had taught him. At the top,",
 "explain": "Question: How does binary search work, and what is its time complexity?\nAnswer:",
 "list": "Here is a short list of the planets of the solar system in order from the Sun, with one fact about each:\n1. Mercury -",
}
def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))
res = {}
try:
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5); break
        except Exception:
            if p.poll() is not None: raise SystemExit("server died")
            if time.time() - t0 > 900: raise SystemExit("server start timeout")
            time.sleep(3)
    for name, pr in prompts.items():
        r = post("/completion", {"prompt": pr, "n_predict": npred, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": False, "return_tokens": True, "stream": False, **({"n_probs": PROBS} if PROBS else {})})
        tm = r.get("timings", {})
        res[name] = {"tokens": r.get("tokens"), "content": r.get("content"), "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
                     "probs": r.get("completion_probabilities"), "predicted_per_second": tm.get("predicted_per_second"), "n_predicted": tm.get("predicted_n")}
        print(name, res[name]["n_predicted"], res[name]["draft_n"], res[name]["draft_n_accepted"], res[name]["predicted_per_second"], flush=True)
finally:
    p.terminate()
    try: p.wait(60)
    except Exception: p.kill()
json.dump(res, open(outp, "w"))
