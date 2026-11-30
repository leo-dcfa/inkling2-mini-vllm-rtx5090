# Inkling 2 Mini on one RTX 5090 (vLLM)

Serve [Thinking Machines' Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on one
GeForce RTX 5090 (32 GiB) with upstream [vLLM](https://github.com/vllm-project/vllm) in a container. You get an
OpenAI-compatible API with reasoning, tool calls and image input, using the model's own DSpark drafter.

Nothing here patches vLLM or the model. The recipe pins what runs and checks it, keeps the server on this machine
unless you add a key, and explains every setting.

## What it runs

- **Model:** `thinkingmachines/Inkling-2-Mini` at commit `b85c3cfa`, Apache-2.0. A 26.4B looped mixture of experts
  with 3.4B parameters active per token. Its routed experts come quantized by the publisher: NVFP4 in layers 0–19 and
  MXFP8 in layers 20–23. The weights are ~20 GB, including the 0.6 GB drafter.
- **Engine:** vLLM nightly at commit `87d2ad0` (2026-11-29), pinned by image digest. The first build to serve
  Inkling 2 Mini was `647a768` (2026-11-22). This one adds three Inkling fixes from upstream: prefill reading the
  conv cache in tiles that end in padding ([#70246](https://github.com/vllm-project/vllm/pull/70246)), long streamed
  tool arguments no longer re-parsed ([#69297](https://github.com/vllm-project/vllm/pull/69297)), and no Triton
  recompiles in prefill ([#69452](https://github.com/vllm-project/vllm/pull/69452)).
- **Defaults:** up to 4 requests at once, 131,072 tokens per request, an fp8 KV cache, and DSpark drafting 7 tokens at
  a time.

## Quick start

Requirements: Linux x86_64, an RTX 5090, Docker with the NVIDIA Container Toolkit, curl, sha256sum, ~60 GB of disk
(a 10 GB download that takes 36 GB unpacked, plus 20 GB of weights).

```bash
git clone https://github.com/leo-dcfa/inkling2-mini-vllm-rtx5090.git
cd inkling2-mini-vllm-rtx5090
./fetch.sh          # download the weights, check every file's sha256
./start.sh          # check the image and the weights, start the server on 127.0.0.1:8000
./check.sh          # smoke tests
./stop.sh           # stop it and free the GPU
```

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini",
  "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
  "chat_template_kwargs": {"reasoning_effort": "low"}
}'
```

## Settings

Every setting lives in [`recipe.env`](recipe.env), each with a comment saying what it does. To change one for your
machine, put `KEY=value` lines in a `.env` file next to it (git-ignored), or set it in the environment for one run:
`CONTEXT=65536 ./start.sh`. The environment wins over `.env`, and `.env` over `recipe.env`.

The scripts read `.env` as plain lines and never run it. They accept only the keys `recipe.env` defines, each at most
once per file, and print every value that came from your environment, so a stray `export PORT=…` can't change the
server unseen.

`DRY_RUN=1 ./start.sh` prints the exact `docker run` command and changes nothing.

### The server flags, one by one

| Flag | Why |
| --- | --- |
| `--max-model-len 131072` | The longest prompt + reply one request may have. |
| `--max-num-seqs 4` | Up to 4 requests decode together. They share one pool of KV-cache memory instead of each reserving a full window. At the defaults the pool holds ~186K tokens: four 40K conversations fit together, two 100K ones do not. When the pool is full, vLLM pauses a request and recomputes it later; it does not refuse a request for lack of room. |
| `--gpu-memory-utilization 0.95` | vLLM may use 95% of the 32 GiB. Weights and the drafter take ~19 GiB, and most of the rest becomes the KV cache. |
| `--kv-cache-dtype fp8` | Stores attention keys and values in 8 bits instead of 16, so the same memory holds twice the context. It is lossy: a long reply can differ in places from a bf16 one. `KV_DTYPE=auto` gives bf16. |
| `--enable-prefix-caching` | A conversation's earlier turns stay in the KV cache after the reply, so the next turn reuses them instead of reading the whole history again. The oldest entries go first when space is needed. |
| `--speculative-config {"method":"dspark",...}` | The checkpoint ships its own drafter (`mtp.safetensors`). It proposes 7 tokens, and the model checks all 7 in one pass. The model's own choice always wins, so replies have the same distribution as without drafting. vLLM accepts only 7 for this checkpoint (its block size minus 1). Probabilistic drafting measured 13% faster than greedy on this card (228.6 vs 201.4 tok/s). |
| `--reasoning-parser inkling` | The model's thinking goes into the `reasoning` field, not into the answer. |
| `--enable-auto-tool-choice --tool-call-parser inkling` | Tool calls come back as `tool_calls`, not as text. |

**Reasoning effort** is a word the chat template takes, sent per request as
`"chat_template_kwargs": {"reasoning_effort": "low"}`. Allowed values: `none`, `minimal`, `low`, `medium`,
`high` (the default when unset), `xhigh`, `max`, or a number from 0 to 0.99. Any other word gets HTTP 400. Even
`none` still thinks a little.

### The pi adapter (optional)

[harness-hub/Inkling-2-Mini-pi-adapted](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted) is a LoRA
adapter (rank 32, attention only) trained with RL for the [pi](https://pi.dev) coding agent at reasoning effort high.
The recipe pins it at commit `14b5b5ad`, with both files' sha256s in [`ADAPTER_SHA256SUMS`](ADAPTER_SHA256SUMS). It is
off unless you ask for it:

```bash
./fetch.sh adapter       # download its vllm/ folder (~50 MB) into ADAPTER_DIR, check both files
./start.sh --adapter     # check them again, then serve inkling-pi beside inkling-2-mini
./check.sh --adapter     # the smoke tests, against inkling-pi
```

`ADAPTER=on` in `.env` does the same as `--adapter` on every start. Clients pick the adapter by asking for the model
`inkling-pi` (`ADAPTER_NAME`); `inkling-2-mini` stays the plain model. Its card says to use reasoning effort high only,
and chat completions rather than the Responses API.

| Flag | Why |
| --- | --- |
| `--enable-lora --max-lora-rank 32` | Turns on vLLM's LoRA support and sizes its buffers for an adapter of rank up to 32 (`ADAPTER_RANK`). |
| `--lora-modules inkling-pi=/adapter` | Loads the adapter at start, from `ADAPTER_DIR` mounted read-only at `/adapter`. |

What it costs on this card (same benchmark as [Performance](#performance), 2 runs each): with the adapter loaded, the
base model decodes at ~219 tok/s for one request (228.5 without LoRA) and 4 requests are unchanged (~498 tok/s);
requests to the adapter itself run at ~194–211 tok/s for one request and 359–445 tok/s for 4. Prompt processing is
unchanged. The adapter's card reports ~40% fewer output tokens per solved task, which more than makes up for it.

## What makes it safe

| What | How |
| --- | --- |
| The engine is the pinned build | A missing image is pulled by digest only. Before every start, `start.sh` hashes the image's layer list and refuses any image whose layers differ, which also covers a copy moved with `docker save`/`docker load` under another name. The container is started with `--pull never`, so the image that was checked is the one that runs. |
| The weights are the pinned files | `fetch.sh` downloads from one fixed commit over HTTPS only (redirects included), and `SHA256SUMS` lists every file's hash. `start.sh` re-checks all of them on the first start and whenever the folder, the list or any file changes (path, size, inode, modify or change time). |
| Nothing outside this machine can reach it | The port is published on `127.0.0.1` only. Any other `BIND` makes `start.sh` refuse unless `API_KEY_FILE` points at a key file: mode 600 or 400, its first line at least 16 characters. (vLLM serves with no key at all when the key is empty, so a blank line is refused.) The key is passed into the container by name, not on the command line. It is still visible to anyone who can run `docker inspect`, which on most systems means root or the `docker` group. |
| The container gets as little as it needs | It runs as your user, not root, with every Linux capability dropped and `no-new-privileges`. It sees one GPU, mounts the weights read-only, has a private 8 GiB `/dev/shm` instead of the host's, and keeps at most 100 MB of logs. |
| It is told not to phone out | Hugging Face is set offline (the weights are local, and no token is passed) and vLLM's usage statistics are off. These are settings, not a firewall: the container is on Docker's normal network. |
| No code from the model repo runs | Inkling 2 is built into vLLM, so `--trust-remote-code` is not used. |
| It only touches its own container | `start.sh` and `stop.sh` act only on a container carrying this recipe's label. |
| A crash doesn't loop | If the server stops or restarts while loading, `start.sh` prints its last 40 log lines, removes it and stops, instead of letting Docker restart it on the GPU for ever. |

The one writable mount is the compile cache (`CACHE_DIR`). Triton and CUDA keep the kernels they build on the first
start there, so later starts take ~20 s instead of ~2 minutes. Each image build gets its own folder.

## Performance

Measured on 2026-11-30 with this recipe as committed: the `87d2ad0` build in the locked-down container, on one RTX
5090. The tool is a standard-library benchmark for any OpenAI-compatible server: a fixed prompt panel, temperature
1.0 (the model's default), thinking on (effort unset = high), token counts from the server's usage stats.

| What | Result | How |
| --- | ---: | --- |
| Decode, one request | 228.5 tok/s | 512-token replies, median of 6, first run after a start |
| Drafts accepted per step | 2.39 | same run (from vLLM's metrics) |
| Decode, 4 requests | 496 tok/s total | 4 × 512-token replies at once, median of 8 rounds |
| Prompt processing | 15.7–16.1K tok/s at 4K tokens, 14.7K at 32K | cold prompts, kernels already compiled |
| Start | 20 s | `./start.sh` to ready, compile cache warm |
| First start | 124 s | including the full weights check and an empty compile cache |

The single-request figure is the same as the earlier root launcher's (228.6 tok/s on `647a768`), so the container's
limits cost nothing measurable. Reruns on a server that has already answered the panel sample other tokens and land
between 218 and 234 tok/s. The first prompt of each new length is slow (748 tok/s at 4K) while Triton compiles its
kernels into the compile cache. That happens once per image.

One request is at the card's limit: each verify step reads ~17.9 GB, and 1,687 GB/s of measured memory bandwidth
allows ~94 steps a second, while the run made ~96. Going faster needs a drafter whose guesses are accepted more
often, not more tuning of this one.

### What the fp8 KV cache costs

Measured on 2026-11-30 against the same server with a bf16 KV cache (`KV_DTYPE=auto CONTEXT=65536`), everything else
the same. Each setting was also run twice against itself, and those repeats were identical, so the differences below
come from the cache's precision alone.

| Test | fp8 against bf16 |
| --- | --- |
| Same next token, fed the same text (2.6K / 21K / 32K / 58K-token documents) | 99.9% / 98.8% / 97.9% / 97.8% of positions |
| Mean KL divergence over the top 5 tokens | 0.002–0.009 nats; on the 58K document, 0.0005–0.02 per 8K block, with no steady rise |
| 20 greedy replies (thinking on, effort low) | all 20 worded differently after the first ~14% of the text; the four with one right answer (time, percentage, equation, area) were right in both |
| A passphrase hidden at 10%, 50% and 90% of ~58K tokens | found at every depth in both |

So fp8 changes which words the model picks about once in 50 tokens, enough that long replies drift apart, without
any sign of wrong answers or lost long-context recall in these tests. In return it doubles the context: bf16 holds
83,028 tokens of KV cache at these settings, against 186,206 with fp8. If exact bf16 behaviour matters more than
context, set `KV_DTYPE=auto` and `CONTEXT=65536`.

To repeat it on your machine, with the server running on fp8 and then restarted on bf16:

```bash
export MODEL_DIR=…                      # as in your .env, for the model card it reads
tools/kv-quality.py docs                # the four fixed documents, built from local files
tools/kv-quality.py collect fp8 && tools/kv-quality.py greedy fp8 && tools/kv-quality.py noise fp8
KV_DTYPE=auto CONTEXT=65536 ./start.sh
tools/kv-quality.py collect bf16
tools/kv-quality.py compare bf16 fp8
./start.sh                              # back to the defaults
```

## Limits

- **Context per request:** 131,072 tokens. vLLM's KV cache for this model holds ~186K tokens in the ~8.5 GiB that is
  left, so a single 256K request does not fit with these flags.
- **No DFlash2 drafter:** a separately trained DFlash2 drafter is reported to be accepted far more often than DSpark,
  but vLLM cannot run it for Inkling yet.
- **vLLM nightly:** no release of vLLM serves Inkling 2 Mini yet (v0.34.0 does not). When one does, the recipe moves to it.

## Updating the pins

### A new checkpoint commit

Set `MODEL_REV` (all 40 characters) and a new `MODEL_DIR` in `recipe.env`, then rebuild `SHA256SUMS`. A large file's
sha256 is Hugging Face's own LFS record. A small file is stored in git, whose ids are SHA-1, so it is downloaded and
hashed:

```bash
REPO=thinkingmachines/Inkling-2-Mini REV=<the new commit>
curl -fsS --proto '=https' "https://huggingface.co/api/models/$REPO/tree/$REV?recursive=true" -o tree.json
python3 -c 'import json; [print(f["lfs"]["oid"] + "  " + f["path"]) for f in json.load(open("tree.json")) if f.get("lfs")]' > lfs.txt
python3 -c 'import json; [print(f["path"]) for f in json.load(open("tree.json")) if f["type"] == "file" and not f.get("lfs") and f["path"] != ".gitattributes"]' |
  while read -r f; do curl -fsSL --proto '=https' "https://huggingface.co/$REPO/resolve/$REV/$f" | sha256sum | sed "s|-\$|$f|"; done > small.txt
LC_ALL=C sort -k2 lfs.txt small.txt > SHA256SUMS
rm tree.json lfs.txt small.txt
```

Read the diff of `SHA256SUMS` and the model card's changes, then `./fetch.sh` and `./start.sh`. Run against
`b85c3cfa`, these commands reproduce this repo's `SHA256SUMS` exactly.

### A new vLLM build

```bash
docker pull vllm/vllm-openai:<tag>
docker image inspect --format '{{index .RepoDigests 0}}' vllm/vllm-openai:<tag>     # IMAGE
docker image inspect --format '{{range .RootFS.Layers}}{{println .}}{{end}}' vllm/vllm-openai:<tag> \
  | grep . | sha256sum                                                                   # IMAGE_LAYERS_SHA256
```

Put both in `recipe.env`, start it, run `./check.sh`, and re-measure before trusting the numbers above.

## Files

```
recipe.env    every setting, with what it does
SHA256SUMS    the checkpoint's files and their sha256
ADAPTER_SHA256SUMS   the pi adapter's two files and their sha256
common.sh     reads the settings as data and checks them (used by the others)
fetch.sh      download the checkpoint (or the adapter), check it
start.sh      check the key rule, the image and the weights, start the server, wait until it answers
stop.sh       stop this recipe's container
check.sh      smoke tests (tools/check.py, Python standard library only)
tools/kv-quality.py   the fp8-against-bf16 KV cache comparison behind the README's table
```

## License

Apache-2.0 ([LICENSE](LICENSE)), for this repository's scripts and text. The model is Apache-2.0 under Thinking
Machines' [acceptable use policy](https://thinkingmachines.ai/model-acceptable-use-policy/). vLLM is Apache-2.0. The
vLLM image includes NVIDIA CUDA components under NVIDIA's own licenses.
