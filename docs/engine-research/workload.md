# What the real workload looks like

Offline analysis of the router's own event log and the saved conversation states. No model was loaded, no request was sent, no text is quoted here. Numbers only.

## Conclusion

1. **The workload is agentic coding with long, mostly cached prompts.** A typical turn carries a 14k-token prompt, of which 95% is already in the cache. It writes about 220 tokens. Prefill is the cheap part once the cache exists; generate is about 80% of compute time.
2. **The prefix cache is worth far more than any drafting trick.** Over the real-client turns, 532k prompt tokens arrived and 26k were prefilled (5%). Without the cache, prefill alone would have taken about 4,400 s instead of 219 s, at the 121 tok/s this Mac prefills at.
3. **A Rust host loop will not speed up decode on the Mac.** Of 158 ms per generate step, 74% is waiting for the GPU, 18% is the MTP draft, 6% is submitting the decode. Everything the host does (sampling, emit, scheduling, checkpoints) is about 2%. The gain has to come from kernels, memory traffic and fewer weights read per token.
4. **N-gram drafting is a fallback, not a win, next to a trained draft head.** Simulated on real token ids, the best prompt-lookup setting gives 1.45 to 1.6 tokens per step on agent turns. The live MTP head already gives 3.4 (72% of drafted tokens accepted). The desktop A/B in `docs/PERF.md` found the same: adding an n-gram drafter on top of MTP changed speed by -1.4 to -4.8%.
5. **N-gram drafting does shine in one place: tool-call arguments.** There it reaches 2.5 to 3.6 tokens per step. Qwen's native tool format writes arguments as raw text, so the "code inside JSON escapes" failure does not occur for this model family. For a JSON-argument model, a proxy test loses about 20% of the tokens per step.
6. **The data is thin.** Two days of real use on one laptop, 58 real-client requests, 7 agent conversations at token level. Treat every ratio as a first estimate. The last section says what to log to firm it up.

## 1. What traces exist

| Source | What it holds | Usable for |
|---|---|---|
| Router event log (`cache-events-<day>.jsonl`), laptop | 2 days, 134 `request` events, 72 `usage` events, per-minute `sample` events | Prompt size, cache reuse, output length, speeds, per-step time split, MTP acceptance. No text. |
| Saved conversation states (`.park` slot files), laptop | 18 conversations, each the final token ids plus the model state | Full token-level structure: roles, tool calls, thinking, code. Prompt and reply are in one id stream. |
| Router event log, desktop | 12 days, but only 77 `request` events (one active day, 9 Dec), rest are health samples | Cross-check only. Mostly benchmark clients. |
| Saved states, desktop | 28 readable conversations from 9 Dec: 27 short single-turn tests, 1 agent run of 3 turns | Cross-check only. |
| Request bodies (`CAPTURE`) | Not set on either machine. No capture directory exists. | Would give exact prompts and replies. See section 6. |

The slot files store token ids in the file header, so prompt and reply structure can be read without running a model. The vocabulary was read from the model file's metadata. Special-token ids mark roles, tool calls and thinking.

Who sent the requests (laptop, 134 requests):

| Client | Requests | Treated as |
|---|---|---|
| OpenCode (coding agent) | 44 | real, 10 conversations |
| another OpenAI-API chat client | 14 | real, 4 conversations |
| scripted benchmark clients (urllib, speed bench, curl) | 76 | not real; excluded from the workload numbers |

Of the 18 saved states, 7 are agent conversations (they contain tool results), 3 are short chat or title requests, 8 are synthetic benchmark prompts (one system message, 8.5k tokens, 2 turns). The synthetic ones are left out below unless stated.

## 2. Prompt and reply sizes (real clients, laptop)

OpenCode requests, n = 44 (percentiles are p10 / p50 / p90 / max):

| Quantity | p10 | p50 | p90 | max |
|---|---|---|---|---|
| Prompt tokens | 10,808 | 14,142 | 19,348 | 20,960 |
| Tokens actually prefilled (not cached) | 31 | 257 | 2,233 | 4,690 |
| Tokens reused from cache | 9,666 | 13,182 | 19,234 | 20,772 |
| Output tokens | 44 | 224 | 1,015 | 3,182 |
| Generate speed (tok/s) | 15.0 | 23.3 | 31.4 | 31.9 |
| Turn wall time (s) | 8.4 | 28.4 | 179 | 496 |

The second chat client sends much smaller prompts (median 2.9k, max 5.1k) and output of a similar size (median 415).

Five of the ten OpenCode conversations are single-request side calls: prompt 1.5k to 1.9k tokens, 11 to 28 output tokens (title-style requests), plus one 10.8k call. The other five are real agent conversations.

Saved agent states (n = 7): final length 9.5k to 20.9k tokens, median 15.2k. Where the context goes, by role, summed over those 7:

| Role | Share of context |
|---|---|
| System (instructions plus tool definitions) | 58% |
| Tool results | 22% |
| Assistant output | 13% |
| User messages | 7% |

Of the 10 conversations that start with a system opening, 4 share an identical opening of about 9.5k to 9.7k tokens (pairwise longest common prefix 9.5k to 9.7k), 3 share a 6.2k-token variant, and 3 are short title-style requests with an opening of 200 to 300 tokens. Where the 9.6k opening applies it is about two thirds of a median prompt.

## 3. Turns, growth and cache reuse

OpenCode, 5 agent conversations: 6, 6, 8, 8 and 11 turns (mean 7.8). Median gap from one request finishing to the next finishing: 42 s (p90 139 s). That includes the next turn's own compute, so the tool runtime is shorter.

| Quantity (turn 2 and later, n = 33) | p10 | p50 | p90 |
|---|---|---|---|
| Share of the prompt found in cache | 90.0% | 98.9% | 99.8% |
| New tokens added since the previous turn | 105 | 413 | 1,790 |

Mean cache share is 96.3%. Growth per turn is the previous reply plus the tool result, so the previous turn's prompt is a prefix of the next one in nearly every case. In the saved states, assistant messages keep their thinking text in the history (19 of 33 non-empty), so the client replays it and the prefix stays intact.

The other chat client is different: over 10 later turns the median share is 99.8% but p10 is 0%. Some turns start from an edited or branched history and miss the cache entirely. One in ten of that client's turns pays full prefill.

Parked state size, from 18 saved states: a fixed 305 MB plus 18 KB per token (the hybrid model's recurrent state plus a q8 KV cache). A 20k-token conversation parks at about 0.67 GB. The fixed part dominates short conversations. The router's 8 GB park budget therefore holds roughly 12 to 25 conversations.

## 4. Decode versus prefill

OpenCode turns, laptop (M2 Air, 24 GB, Qwen 35B-A3B IQ3, MTP draft length 3):

| | Value |
|---|---|
| Prefill rate (prompts over 500 tokens) | median 126 tok/s, p90 171 tok/s |
| Generate rate | median 23 tok/s, aggregate 20.0 tok/s |
| Compute time, prefill | 219 s (19%) |
| Compute time, generate | 942 s (81%) |
| Prefilled / reused / total prompt tokens | 26.5k / 505.6k / 532k |
| Prefill time with no cache, same rate | about 4,400 s |
| Output tokens | 18.8k |

The cache removes about 95% of prefill work. What remains of prefill is the first turn of a conversation, a re-render after a cache miss, and the new 400 tokens per turn. Cold starts in the log: 5 of 44 OpenCode turns.

Cost of one generate step (OpenCode, 5,960 steps, mean 158 ms, 3.4 tokens per step):

| Part | ms per step | Share |
|---|---|---|
| Wait for GPU (sync) | 117.0 | 74.0% |
| MTP draft | 29.0 | 18.3% |
| Decode submit | 9.3 | 5.9% |
| Speculative bookkeeping | 1.0 | 0.6% |
| Sampling | 1.4 | 0.9% |
| Everything else (gap, prep, yield, checkpoint, emit) | 0.4 | 0.3% |

MTP is live and strong on this workload: 72% of drafted tokens accepted (p50 80%, p10 59%), 3.4 of a maximum 4 tokens per step. One caution: a MoE verifies several tokens per step, and each token may route to different experts. Part of the 117 ms is therefore the cost of reading more expert weights for the extra tokens. This is a reasoned guess from the step time, not a measurement here.

Desktop cross-check (28 OpenCode requests, mostly short tests): prefill median about 200 tok/s, generate median 27 tok/s, MTP acceptance 55% (2.2 tokens per step), cache share 80%. Too few requests to weigh against the laptop.

## 5. What the model writes, and how well n-gram drafting would do

### Output mix (7 agent conversations, 12,809 output tokens)

| Type | Share of output tokens |
|---|---|
| Thinking | 45.0% |
| Prose answer | 20.7% |
| Tool-call structure (tags, function name, parameter names) | 11.2% |
| Tool-call argument: shell command | 9.4% |
| Tool-call argument: file or edit content (code) | 7.6% |
| Tool-call argument: other (paths, patterns, short strings) | 5.8% |

So 34% of agent output is tool-call syntax or arguments, and 45% is thinking. Code that is not inside a tool call (fenced code in prose) is under 1% for agent turns and 15% to 27% for the chat-style conversations. Tool calls per assistant message: 0 in 8, 1 in 16, 2 or more in 12 of 36 (parallel calls are common). In these 7 conversations the output of a tool call is raw text between tags, not JSON.

The 3 short chat conversations: 57% prose, 27% code, 16% thinking.

### Method of the drafting simulation

For every assistant message, at each step: take the last n tokens, find the most recent earlier occurrence of that n-gram anywhere before the current position (system prompt, tool results and earlier replies included), draft the k tokens that followed it, and accept the longest prefix that matches what the model actually wrote. Then advance by accepted + 1 (the verified token). This uses the real token ids stored in the slot files, so no tokenizer approximation is involved. It assumes verification cost about equals one normal step, which flatters wide drafts on a MoE.

Types are assigned by the token that starts the step. A draft that crosses a type boundary is credited to the starting type.

### Results, agent conversations (12,809 tokens)

| n | k | Steps with a draft | Accepted of drafted | Tokens per step |
|---|---|---|---|---|
| 2 | 3 | 50.5% | 32.6% | 1.49 |
| 2 | 5 | 48.3% | 23.5% | 1.56 |
| 3 | 3 | 27.7% | 47.7% | 1.40 |
| 3 | 5 | 24.7% | 36.8% | 1.45 |
| 3 | 8 | 22.8% | 27.0% | 1.49 |
| 3 | 16 | 21.4% | 15.4% | 1.52 |
| 4 | 3 | 18.8% | 55.4% | 1.31 |
| 4 | 5 | 16.0% | 44.8% | 1.36 |
| 4 | 8 | 14.4% | 33.5% | 1.38 |
| 4 then 3 then 2 (fallback), k = 5 | | 47.2% | 25.3% | 1.59 |

Best single setting: n = 2, k = 16 gives 1.65 tokens per step, but it drafts on nearly half the steps and wastes most of the draft. Short n finds more drafts and accepts a smaller share; long n is picky and accurate. Draft length beyond 5 barely helps.

By output type, n = 3, k = 5 (tokens per step; the live MTP average is 3.4):

| Type | Steps with a draft | Accepted of drafted | Tokens per step |
|---|---|---|---|
| Tool-call argument: other | 54% | 86% | 3.33 |
| Tool-call argument: code | 53% | 57% | 2.50 |
| Tool-call structure | 53% | 56% | 2.47 |
| Tool-call argument: shell | 39% | 40% | 1.79 |
| Prose answer | 24% | 26% | 1.31 |
| Thinking | 16% | 22% | 1.18 |

With longer drafts (n = 3, k = 16): tool-call arguments reach 3.2 to 3.7 tokens per step and code 3.15; thinking stays at 1.19.

Other conversation groups, n = 3, k = 5: chat-style conversations (1.5k tokens) 1.22 tokens per step; synthetic benchmark prompts 1.05 (they have no repeated text); the desktop's single agent run (15.6k tokens, almost all thinking and prose) 1.24.

### The JSON-escape failure case

This model writes tool arguments as raw text inside `<parameter=...>` tags. A file read result in the context is also raw text, so copying a span of it into an edit matches token for token. That is why code arguments accept 57% of drafted tokens here.

For a model that writes arguments as JSON, newlines and quotes are escaped on output while the tool results in the context are not. To size this, I used a proxy: a regex word and punctuation splitter in place of the real tokenizer (the `tokenizers` package is not installed here, and the real vocabulary is not available as a tokenizer). On 35 argument values of at least 80 bytes (n = 3, k = 5):

| Output form | Tokens per step | Steps with a draft | Accepted tokens per output token |
|---|---|---|---|
| Raw text | 2.10 | 36.9% | 53.3% |
| JSON-escaped | 1.69 | 26.5% | 41.5% |

So the loss is real but moderate: about 20% fewer tokens per step in arguments, not a collapse. The proxy tokenizer is coarse and the sample is small. Treat it as the direction, not a number to plan around.

## 6. Implications for the engine

**Prefix cache.**
- It is the single largest lever. 95% of prompt tokens come from it on agent turns; losing it would multiply prefill time by roughly 20.
- Design the cache around per-conversation exact-prefix reuse plus a shared static opening (about 6k to 9.7k tokens, shared by the agent conversations that use the same mode). Both are in the router today; an engine should own them natively.
- The cache must survive client history edits gracefully. One client misses on about 1 turn in 10. Support partial-prefix reuse with the longest common prefix, not whole-prompt keys.
- Park size is a fixed 305 MB plus 18 KB per token on this hybrid model. State checkpoints, not KV, set the floor. A smaller state or fewer checkpoints directly raises how many conversations stay warm.

**Prefill versus decode.**
- After caching, prefill is a fifth of compute and generate is four fifths. Optimise decode first on any hardware with a warm cache; optimise prefill for the cold start and for 4k-token tool results.
- Prefill at 126 tok/s on the M2 Air makes every cache miss expensive (a 14k-token prompt is about 110 s). Cache correctness matters more than prefill speed.

**Host code and language.**
- On Metal the host overhead is about 2% of step time. The wait for the GPU and the draft head are 92%. A Rust rewrite of the scheduling and sampling code cannot move this much. Rust is justified for safety, modularity and simple builds, not for decode speed.
- Reducing the MTP draft cost (29 ms, 18%) and the cost of verifying 4 tokens through a MoE are the decode levers visible in this data.

**Drafting.**
- Keep the trained draft head (MTP) as the primary drafter. It beats the best n-gram setting by about 2x in tokens per step on this workload.
- N-gram lookup is worth building as a cheap fallback for models with no draft head (about 1.45 to 1.6 tokens per step at best, before verification cost), and as an optional extra only inside tool-call arguments, where it reaches 2.5 to 3.7 tokens per step. A gate on region (inside a tool call) and on match length (n of at least 3) would avoid the waste seen outside tool calls.
- Do not expect a stacked MTP plus n-gram chain to help. The desktop A/B already measured -1.4 to -4.8%.
- Thinking is 45% of agent output and almost never repeats earlier text (1.18 tokens per step). Drafting will not speed it up. Capping or compressing thinking is a bigger lever than drafting it. The router already sets low reasoning effort.
- If the engine supports JSON-argument models, plan for roughly 20% lower n-gram gains than shown here.

## 7. Limits of this data, and the logging that would fix it

Limits:
- Small sample: two days, 58 real requests, 7 agent conversations at token level. Slot files hold only the most recent state of each conversation, which biases toward long, recent ones.
- Event `est_tokens` is the router's estimate; reuse and prefill counts come from the backend and are exact.
- The drafting simulation scores greedy match against what was actually sampled. Sampled decoding with a draft verifier may accept a bit differently.
- Prefill and step timings are for one M2 Air with a 3-bit quant. Other hardware moves the prefill-to-decode ratio, not the cache share or the output mix.
- Vocabulary and format assumptions come from one model family (Qwen's XML-style tool calls).

Logging to add (all local, nothing leaves the machine):
1. Set `CAPTURE` on both machines. It keeps request bodies (last 24 per conversation) and feeds `tools/replay-bench.py`. This is the cheapest step and gives exact prompts.
2. Add a per-turn token log: prompt token ids and output token ids as separate arrays, kept for a rolling window. With these, every number above can be recomputed for every turn, not just the last state of 18 conversations.
3. Log per generate step: draft length, accepted count, and step time, per turn. The router logs only per-turn totals today, which hides how acceptance varies inside a reply.
4. Tag each request with a client label and a flag for scripted benchmark traffic, so real and bench turns separate without guessing from client names. Today 76 of 134 requests are bench traffic.
5. Log tool-call regions: start and end token position of each call and argument, so type-split acceptance can be measured live instead of by re-parsing.
6. For the MoE: log expert routing per step (the repo already has an expert-stats format) together with draft width, to measure the verify cost of wide drafts directly.
7. Log client-driven cache misses with the reason (history edited, system prompt changed, conversation tag changed). This would explain the 1-in-10 misses for the second client.

A few weeks of this on the laptop would give a few thousand turns and make the type split and the cache-miss analysis statistically solid.
