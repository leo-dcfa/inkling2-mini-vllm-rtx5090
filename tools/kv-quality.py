#!/usr/bin/env python3
"""Compare the KV cache's precision on a running vLLM server: run once with KV_DTYPE=fp8, once with KV_DTYPE=auto
(bf16, CONTEXT=65536), and compare. Standard library only. The README's "What the fp8 KV cache costs" came from this.

  tools/kv-quality.py docs                 build the fixed documents (once, so both runs read the same text)
  tools/kv-quality.py collect LABEL        teacher-forced logprobs, greedy replies, needle -> LABEL.json
  tools/kv-quality.py greedy LABEL         the greedy replies again (run-to-run noise)
  tools/kv-quality.py noise LABEL          compare LABEL with its own repeats
  tools/kv-quality.py compare REF TEST     report TEST against REF, e.g. compare bf16 fp8

Settings come from the environment: URL (default http://127.0.0.1:8000), MODEL (inkling-2-mini), MODEL_DIR (for the
model card), API_KEY (if the server has one), and OUT (where documents and results go; default ./kv-quality).
"""
import json, math, os, statistics, sys, sysconfig, urllib.request

URL, MODEL = os.environ.get("URL", "http://127.0.0.1:8000").rstrip("/"), os.environ.get("MODEL", "inkling-2-mini")
KEY = os.environ.get("API_KEY", "")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("OUT", "kv-quality")
DOCS, RES = os.path.join(OUT, "docs"), os.path.join(OUT, "results")
TOPK = 5
NEEDLE = "Note for the reader: the passphrase for the archive room is violet-harbour-42."
QUESTION = "What is the passphrase for the archive room? Answer with the passphrase only."

PROMPTS = [
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "Explain in four sentences why the sky is blue.",
    "A train leaves at 09:40 and arrives at 13:15. How long is the journey? Show the steps.",
    "Write a SQL query that returns the three customers with the highest total order value.",
    "Summarise the causes of the First World War in one paragraph.",
    "Write a bash one-liner that counts the lines of every .py file under the current folder.",
    "What is 17% of 2,340? Show the working.",
    "Translate into French: 'The meeting has been moved to Thursday afternoon.'",
    "Write a haiku about a lighthouse in winter.",
    "Explain what a hash table is to a 12-year-old.",
    "Write a JavaScript function that debounces another function.",
    "List five differences between TCP and UDP.",
    "Solve for x: 3x + 7 = 2x - 5. Explain each step.",
    "Write a short, polite email declining a meeting invitation.",
    "What are the main trade-offs between SQLite and PostgreSQL for a small web app?",
    "Write a Rust function that reverses the words in a sentence.",
    "Describe the water cycle in five steps.",
    "Write a regular expression that matches an ISO 8601 date (YYYY-MM-DD) and explain it.",
    "Give three tips for writing clear commit messages.",
    "If a rectangle has a perimeter of 30 and a length of 9, what is its area?",
]


def post(path, body, timeout=1800):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {KEY}"} if KEY else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def ntok(text):
    return post("/tokenize", {"model": MODEL, "prompt": text})["count"]


def build_docs():
    os.makedirs(DOCS, exist_ok=True)
    # Local text only: this repo's LICENSE, the model card, the GPL text where the system has it, and Python's own
    # standard library. Other machines give slightly different documents, so compare runs made on the same machine.
    py = sysconfig.get_paths()["stdlib"] + "/"
    model_dir = os.path.expanduser(os.environ.get("MODEL_DIR", "~/models/Inkling-2-Mini-b85c3cfa"))
    card = os.path.join(model_dir, "README.md")
    gpl = [f for f in ["/usr/share/common-licenses/GPL-3"] if os.path.exists(f)]
    sources = {
        "license": [os.path.join(REPO, "LICENSE")],
        "card": [card],
        "code": [py + f for f in ("argparse.py", "dataclasses.py", "subprocess.py", "typing.py")],
        "long": [card] + gpl + [py + f for f in ("argparse.py", "dataclasses.py", "subprocess.py", "typing.py",
                                                 "inspect.py", "tarfile.py")],
    }
    targets = {"license": None, "card": None, "code": 32000, "long": 58000}
    for name, files in sources.items():
        text = "\n\n".join(open(f, encoding="utf-8", errors="replace").read() for f in files)
        if targets[name]:
            lo, hi = 0, len(text)          # longest prefix within the token target
            while hi - lo > 200:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if ntok(text[:mid]) <= targets[name] else (lo, mid)
            text = text[:lo]
        open(os.path.join(DOCS, name + ".txt"), "w").write(text)
        print(name, ntok(text), "tokens")


def teacher_forced(name):
    text = open(os.path.join(DOCS, name + ".txt")).read()
    r = post("/v1/completions", {"model": MODEL, "prompt": text, "max_tokens": 1, "temperature": 0,
                                 "prompt_logprobs": TOPK, "return_token_ids": True})["choices"][0]
    ids, out = r["prompt_token_ids"], []
    for pos, entry in enumerate(r["prompt_logprobs"]):
        if entry is None:
            continue
        top = {int(k): v["logprob"] for k, v in entry.items() if v["rank"] <= TOPK}
        actual = entry.get(str(ids[pos]), {}).get("logprob")
        out.append([min(top, key=lambda k: -top[k]), actual, top])
    return out


def greedy():
    out = []
    for p in PROMPTS:
        m = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": p}],
                                          "max_tokens": 512, "temperature": 0,
                                          "chat_template_kwargs": {"reasoning_effort": "low"}})
        m = m["choices"][0]["message"]
        reasoning = m.get("reasoning") or m.get("reasoning_content") or ""
        out.append(reasoning + "\n<answer>\n" + (m.get("content") or ""))
    return out


def needles():
    text = open(os.path.join(DOCS, "long.txt")).read()
    out = {}
    for depth in (0.1, 0.5, 0.9):
        cut = text.rfind("\n", 0, int(len(text) * depth)) + 1
        doc = text[:cut] + NEEDLE + "\n" + text[cut:]
        m = post("/v1/chat/completions", {"model": MODEL, "max_tokens": 2048, "temperature": 0,
                                          "chat_template_kwargs": {"reasoning_effort": "none"},
                                          "messages": [{"role": "user", "content": doc + "\n\n" + QUESTION}]})
        out[str(depth)] = (m["choices"][0]["message"].get("content") or "").strip()
    return out


def save(label, data):
    os.makedirs(RES, exist_ok=True)
    json.dump(data, open(os.path.join(RES, label + ".json"), "w"))


def kl_top(p, q):
    """KL(p||q) over p's top-k, each renormalised; a token missing from q's top-k gets q's smallest logprob."""
    floor = min(q.values())
    pz = math.log(sum(math.exp(v) for v in p.values()))
    qz = math.log(sum(math.exp(q.get(k, floor)) for k in p))
    return sum(math.exp(v - pz) * ((v - pz) - (q.get(k, floor) - qz)) for k, v in p.items())


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def compare(ref, test):
    R = json.load(open(os.path.join(RES, ref + ".json")))
    T = json.load(open(os.path.join(RES, test + ".json")))
    print(f"== {test} against {ref}")
    for name in R.get("tf", {}):
        if name not in T.get("tf", {}):
            continue
        a, b = R["tf"][name], T["tf"][name]
        n = min(len(a), len(b))
        agree = sum(a[i][0] == b[i][0] for i in range(n)) / n
        kls = [kl_top({int(k): v for k, v in a[i][2].items()}, {int(k): v for k, v in b[i][2].items()})
               for i in range(n)]
        dlp = [abs(a[i][1] - b[i][1]) for i in range(n) if a[i][1] is not None and b[i][1] is not None]
        print(f"  teacher-forced {name:8s} {n:6d} positions: top-1 agreement {agree*100:6.2f}%  "
              f"mean KL {statistics.mean(kls):.5f}  mean |d logprob| of the actual token {statistics.mean(dlp):.4f}")
        if n > 16000:
            for lo in range(0, n, 8192):
                hi = min(n, lo + 8192)
                ag = sum(a[i][0] == b[i][0] for i in range(lo, hi)) / (hi - lo)
                print(f"      positions {lo:6d}-{hi:6d}: top-1 agreement {ag*100:6.2f}%  "
                      f"mean KL {statistics.mean(kls[lo:hi]):.5f}")
    for key in ("greedy", "greedy2"):
        if key in R and "greedy" in T:
            pairs = list(zip(R[key], T["greedy"]))
            same = sum(x == y for x, y in pairs)
            pre = [common_prefix(x, y) / max(len(x), 1) for x, y in pairs]
            print(f"  greedy replies ({ref}.{key} vs {test}.greedy): identical {same}/{len(pairs)}, "
                  f"median shared prefix {statistics.median(pre)*100:.0f}% of the reference text")
    if "needle" in T:
        ok = {d: ("violet-harbour-42" in v) for d, v in T["needle"].items()}
        print(f"  needle in ~58K tokens at depth 10/50/90%: {ok}  answers {T['needle']}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "docs":
        build_docs()
    elif cmd == "collect":
        label = sys.argv[2]
        data = {"tf": {n: teacher_forced(n) for n in ("license", "card", "code", "long")}}
        data["tf_repeat"] = {n: teacher_forced(n) for n in ("license", "card")}
        data["greedy"] = greedy()
        data["needle"] = needles()
        save(label, data)
        print("saved", label)
    elif cmd == "greedy":
        label = sys.argv[2]
        data = json.load(open(os.path.join(RES, label + ".json")))
        data["greedy2"] = greedy()
        save(label, data)
        print("saved greedy2 for", label)
    elif cmd == "compare":
        compare(sys.argv[2], sys.argv[3])
    elif cmd == "noise":           # the same server twice: teacher-forced repeat and the second greedy pass
        label = sys.argv[2]
        D = json.load(open(os.path.join(RES, label + ".json")))
        repeat = {"tf": D["tf_repeat"], "greedy": D["greedy2"]}
        json.dump(repeat, open(os.path.join(RES, label + "-repeat.json"), "w"))
        compare(label, label + "-repeat")
