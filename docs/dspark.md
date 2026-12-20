# DSpark speculative decoding

`--dspark DIR` turns on speculative decoding with the draft layers (`mtp.*`) of the official DeepSeek-V4.1-Flash
checkpoint. It is **off unless given**.

## Text proposals without draft weights

On the NVIDIA server omit `--dspark` and set either or both flags.
Both default to off. Combining text proposals with DSpark requires
`DSX_SPEC_ROUTE=1` (see below).
These modes require the GGUF expert worker, a prefill chunk of at least
eight tokens and no loop. Image requests use ordinary decoding.

* `DSX_PROMPT_LOOKUP=1` indexes the current prompt. The last five emitted
  tokens must match. Among up to 32 recent occurrences it chooses the
  longest matching suffix (up to 32 tokens), breaking ties by recency.
* `DSX_SUFFIX_DECODING=1` indexes the prompt and extends the index online
  with committed tokens. Among the 64 most recent occurrences of the final
  four tokens it keeps the longest suffix matches (up to 32 tokens).
  Matches shorter than seven tokens require at least two occurrences.
  It proposes a prefix supported by at least two thirds of the matches.
  Overlapping matches predict a repeated period.
* With both flags, prompt lookup gets priority and suffix decoding fills
  gaps. There is at most one verification per iteration.

Each CPU index lasts one request. Proposals contain three to five tokens
within the output and context limits. Missing matches use ordinary steps.
No draft weights, draft hidden state or learned DSpark policy are needed.
Verification still uses GPU scratch space for rollback.

All sources pass deterministic candidates to the same target verifier.
It samples against the target distribution, carries the residual token
after a rejection and keeps only the emitted prefix. Batched and single
token kernels may differ numerically. Sampling can also consume random
draws in a different order. A fixed seed does not guarantee identical text.
Use `RUST_LOG=info,dsx::server::real=debug` for per-source request totals including
passes, offered tokens, kept tokens and elapsed verification time in ms.

## Dynamic routing on the NVIDIA server

Set `DSX_SPEC_ROUTE=1` alongside the desired proposal sources. For example,
enable `DSX_PROMPT_LOOKUP=1 DSX_SUFFIX_DECODING=1` for both CPU indices,
then optionally add `--dspark DIR` for neural fallback. No source is
implicitly loaded by this switch. It overrides `DSX_DSPARK_WINDOW` with
the load controller and uses `dspark-route-control.json` for its state.

* At each step, estimate the committed tokens per millisecond of each
  available text prefix (3–5 tokens). Conditional acceptance estimates
  are separate per source. A rejection updates only the tested prefix.
* The cost model uses CPU expert selections per evaluated row, recent
  ordinary step time and measured verification times. The initial prices
  are calibrated on 1214 T16 with dual RTX 3090. A margin above the plain
  rate accounts for the slower adaptation when one pass spans many tokens.
  Text timing and acceptance estimates reset for each request.
* Only if no text prefix clears this margin can the DSpark load controller
  request a neural block. Otherwise the server takes an ordinary step
  when neither route pays. This is a cascade, not parallel drafting.
  DSpark observes all committed tokens but learns neural acceptance only
  on its own proposals. Its weights still occupy device memory when idle.

Debug logs report text and neural counts separately. The throughput
benefit depends on CPU routing and repetition. Benchmark before enabling.

## Download

The T16 GGUF does not contain the draft layers. `dsx fetch-mtp DIR` fetches them from the official checkpoint:
`config.json`, the index, and only the shards that hold `mtp.*` tensors (about 8 GB of the ~150 GB checkpoint). It is
resumable (run it again after an interruption; present shards are skipped) and checks each shard against the hub's
SHA-256. It needs `curl` and `sha256sum`; `--repo` picks another repository, `--hub` a mirror.

```
./target/release/dsx fetch-mtp /models/dsx-mtp
./target/release/dsx-server ... --dspark /models/dsx-mtp
```

## What it does

The draft stack proposes a block of tokens; the main model checks them in one pass and keeps the accepted prefix
(greedy: argmax agreement; sampled: the first rejection resamples from the rest, so the output distribution is the
main model's). Requests with images decode without drafts.

Where the stack lives: its memory (~8.5 GB at 32 slots, less at 16; `DSX_DSPARK_SLOTS`, default 16 of 128 draft experts resident; 32 measured 1.5 % slower on prose and 2.3 % on code) is set aside before
the experts are placed — on the aux GPU with the most expert room when the stack takes at most a quarter of it,
otherwise on the main GPU. The draft then runs beside the main GPU; the main GPU only writes the hidden states it needs
(`observe`), and the draft side projects that backlog in batches before it drafts. `DSX_DSPARK_GPU=<ordinal>` picks
the GPU.

## When it drafts

A verify pass is not free on a machine whose decode is bound by expert traffic, so drafting pays only where most of a
block is accepted. In measurements that was where the answer **repeats its prompt or itself** (tests for given code,
refactors, edits); on new prose or new code it cost a few percent. The controller (`nvidia/src/spec.rs`) therefore:

- keeps the trigrams of the prompt and of the output so far; drafting is considered only while the last tokens run
  along seen trigrams (two in a row, `COPY_RUN`). Otherwise neither drafts nor probes run.
- cuts each draft by DSpark's confidence head: per position and confidence bin it learns how often this machine's
  verify pass accepts (the raw scores run overconfident; prior: the sigmoid of the logit) and verifies the prefix with
  the most expected tokens per verify ms. The table is kept in `dspark-control.json`.
- while copying, sizes drafts by the measured per-position hit rate and step time, and compares wall time per token
  with and without drafting in windows of 256 copying tokens (the losing mode is retried every 6 windows).
- remembers what it learned in `DSX_STATE_DIR` (or `DIR`)`/dspark-control.json`. After 30 000 copying tokens in which
  it never paid, the next start leaves the stack unloaded for 7 days, and its memory goes to experts. New text never
  counts toward this, so a mostly-chat workload does not switch it off.

## Measured

DeepSeek-V4.1-Flash, T16 experts, RTX 3090 (210 W) as main GPU + CMP 170HX (64 GB) as aux GPU holding the draft,
automatic expert tiering. A/B/A/B phases of the same server build with `--dspark` off/on, after a warm-up of 25
requests; medians of 9 requests per phase (3 per task); per-task rows are means of the 6 requests per mode.

| Workload | off | on | |
|---|---|---|---|
| Code: write a new function | 42.3 | 42.1 | −0.5 % |
| Code: refactor a given module | 42.4 | 45.5 | +7.4 % |
| Code: write tests for given code | 43.6 | 49.1 | +12.4 % |
| **Code, all three** | **42.4** | **45.4** | **+7.0 %** (both "on" phases above both "off") |
| Prose | 43.3 | 43.0 | −0.8 % (both "off" phases above both "on") |

tokens/s. The remaining prose cost is memory: the reserved stack keeps some experts off the GPU. Earlier versions of
the controller without the copy gate measured −2.2 % and −4.4 % on prose. Numbers come from one machine; on two
identical GPUs, or without a GPU with spare memory, the trade-off may differ.

Later changes, each A/B/A/B on the same machine against the step before (25 warm-up minutes per phase):

| Change | Workload | before | after | |
|---|---|---|---|---|
| 16 instead of 32 resident draft experts | prose | 42.5 | 43.2 | +1.5 % (both phases) |
| | code | 46.5 | 47.5 | +2.3 % (phases overlap) |
| confidence cut | code | 45.9 | 47.2 | +2.8 % (both phases) |
| | prose | 43.0 | 42.9 | −0.1 % (phases overlap) |

## Without `--dspark`

Nothing changes: no draft memory is set aside, multi-token GEMVs (prefill chunks) keep their kernels, and every GPU
loads the kernels as built. The kernel image without FMA is a separate opt-in (`DSX_NOFMA`, feature `nofma`).

## Experimental verification windows

Set `DSX_DSPARK_WINDOW=1` with `--dspark` to try longer prefixes while copying.
The normal copy gate, context limits and alternating plain windows still apply.
The controller asks for the full available block, then scores prefixes by expected
tokens per millisecond including catch-up, drafting and verification. It can try
a prefix with at least 85% estimated joint acceptance until that length has two
measurements. The first five timings of each length share equal weight, then
an exponential moving average tracks changes. During the first two passes per
block position in aggregate, losing probes can retry every 16 copying steps.
The confidence cut must be enabled for prefix selection.

This option is off by default. It keeps learned state in `dspark-window-control.json`
and leaves `dspark-control.json` alone. Length timings start fresh on every launch.
Longer verification can increase host expert traffic. Compare against both ordinary
`--dspark` and plain decoding on your workload before enabling it.

For a separate long-copy experiment, set `DSX_DSPARK_WINDOW=copy`.
It waits for 12 previously seen trigrams in a row, then verifies a full
block (minimum four available draft positions). It skips the confidence
cut and uses the measured time including catch-up instead of alternating
plain and speculative periods. If a losing pass accepts nothing or two
successive passes lose, the next 64 decisions use plain decoding. This
cooldown resets for each request. The usual long-term skip for unpaid
drafting uses its own `dspark-copy-control.json`. The threshold is a
heuristic, and a long match can still be expensive with host experts.

Copy probes do not read the target model's top probability. The server
skips that logits scan on both plain and verified steps. It still records
hidden states so that a later draft has a continuous history.

For T16 CPU experts, `DSX_T16_ASSIST=1` lets the dedicated decode
coordinator join the pool during multi-token verification as well as
single-token steps. This requires a separate coordinator CPU and worker
timing disabled. The pool shares a packed list of routed tokens and
retains scratch space up to the largest active workload seen. Verification
still waits for all CPU results in their original layer.

`DSX_DSPARK_WINDOW=budget` uses the same sustained-copy gate but lets
a costly miss delay the next probe longer. The controller sums excess
time across consecutive losses in units of plain steps. After an empty
miss or two losses it waits 50 decisions per excess step, clamped to
64–256 decisions. This targets about 2% retry overhead before clamping,
without guaranteeing a latency bound. A win clears the debt. Each new
request starts with a fresh cooldown. Persistent state is separate in
`dspark-budget-control.json`. This policy trades verification opportunities
for fewer costly retries on requests with many CPU experts.

### Experimental load-aware copying

Set `DSX_DSPARK_WINDOW=load` alongside `--dspark` to enable this policy.
It keeps the draft weights resident even when it chooses plain decoding.
The controller reads the existing CPU pick counter once per decision.
A multi-row pass divides the change by all verified rows, including rejected
drafts. This estimates routed host slots per token, including deferred work.
It cannot predict the exact number of distinct experts in the next pass.

After 12 repeated trigrams, score every available draft prefix against
the recent plain step time. Expected tokens are one plus the sum of prefix
survival probabilities. Start each request with 95% conditional acceptance
per position and update only through the first rejection. The initial cost
in ms for length L and recent load P is 36 + 6L + 0.2P(L+1), a heuristic
from dual 3090 1214 T16 measurements. Scale it by observed round costs,
including catch-up. Require 4% predicted headroom before drafting. After
drafting, give a lower confidence sigmoid 20% weight against recent
acceptance and verify the best nonempty prefix. The budget cooldown still applies to losses.

Request-local estimates reset even when the regular DSpark history is restored
from `dspark-load-control.json`. This policy does not change routing or
the acceptance test. Its priors may be unsuitable for other hosts.

### Shared output head and fixed draft experts

With an auxiliary draft GPU, `DSX_DSPARK_SHARE_HEAD=1` uses the main
GPU's existing output projection via peer copies. The draft expert weights
still have their own storage. On a single GPU the head is already shared.

`DSX_DSPARK_FIXED=1` pins the initial roster selected by saved heat or,
with no history, router bias. Set `DSX_DSPARK_SLOTS` to the desired count
per draft layer (default 16). This disables draft expert swaps, heat
writes and background reads of unused draft experts. It leaves target
expert placement and verification policy unchanged. Do not combine fixed
residency with `DSX_DSPARK_RECYCLE=1`. The latter implies sharing the
head and lends the draft slots to the target between bursts.

### Sharing inactive draft memory on two GPUs

`DSX_DSPARK_RECYCLE=1` is an opt-in experiment for the NVIDIA server.
Use it with `--dspark`, an adaptive auxiliary T16 store, a CPU worker
and a host arena containing every target expert. It was designed for
`DSX_DSPARK_WINDOW=load`. Keep the default off for other configurations.
The auxiliary GPU runs the draft layers. The main GPU applies its existing
output projection to a peer copy of the normalized rows and returns logits.
The auxiliary placement reserves the private draft stack and 256 MiB of
headroom. The main GPU also needs staging buffers for these transfers.

The FP4 draft experts and the tail of the auxiliary T16 store occupy the
same bytes at different times. On first use, flush target swaps, evict
overlapping slots to the CPU and load draft weights. After 64 plain steps
or at request completion, refill the vacant slots with high-scoring CPU
experts of matching types. Draft pointers remain inactive until the next
load. Private attention weights, rings and scratch stay resident throughout.
The two transfers have real costs, especially on short or intermittent
copy runs. The server logs slot counts and elapsed times at both transitions.
The per-pass controller does not price these transitions.

## Knobs for development

| | |
|---|---|
| `DSX_DSPARK_GPU=N` | GPU for the draft stack |
| `DSX_DSPARK_SLOTS=N` | resident draft experts (1–128) |
| `DSX_DSPARK_CUT=0` | verify every chosen draft, without the confidence cut |
| `DSX_DSPARK_PROF=1` | per-draft timing in the log |
| `DSX_DSPARK_DEBUG=1` | norms at fixed points on GPU and in the CPU reference (`core/src/dspark.rs`) for parity checks |
| `DSX_MAIN_GPU=N` | main GPU instead of the measured pick |
| `DSX_Q8R4=1` / `0` | multi-token Q8_0 GEMVs (verify passes, drafts) on `gemv_q8r4`: on with `--dspark`, off without it (main's numerics for prefill chunks) |
| `DSX_VERIFY_FUSE` | experimental NVIDIA multi-token kernels, off by default. Choose a comma-separated subset of `t16,shared,qb,ob,route,fixed` or `all`. Restart between runs. |
| `DSX_NOFMA=1,2` / `auto` | GPU ordinals that load the kernel image built without fused multiply-add, or `auto` for a timing pick per GPU at startup. Off by default; needs a build with `--features cuda,nofma` (a second nvcc pass). A CMP 170HX throttles FFMA and decodes faster without it |
| `dsx spec-draft`, `dsx bench-gemv` | offline acceptance and GEMV measurements |

### Measuring the verifier

Use the same draft source, sampling parameters, GPU expert budgets, initial tier state and QE settings for every run.
For a suffix-only baseline, set `DSX_SUFFIX_DECODING=1 DSX_SPEC_ROUTE=1 DSX_Q8R4=1` and omit `--dspark`.
Keep `DSX_VERIFY_FUSE` unset for the baseline, then enable one choice at a time before combining them.

- `fixed` specializes the R4 kernel for the actual verification width (2–8). It preserves input and output strides.
- `qb` folds RoPE into the 32768×1280 query projection. `ob` applies the HC residual inside the 5120×8192 output projection. `shared` combines the two 5120-column shared expert projections with SwiGLU.
  These three paths require repacked Q8 weights, compatible shapes and no active LoRA. All four Q8 switches require R4 to be enabled. With `fixed`, the fused projections use the same width specialization as the generic GEMV.
- `route` runs one warp per token, then publishes a single handoff for the batch. The single-token path is unchanged.
- `t16` extends `QE_GU=1` to batched T16 decode launches on SM80+ with the current GEMV path. This also affects short resident prefill batches if the separate `DSX_PRE_DEV_NT` experiment is enabled.

Check the number of actual verification passes. A workload with no proposals exercises none of the verifier-specific kernels.
Compare equal-width passes from the same model state and also measure end-to-end decoding with adaptive placement.
A shorter projection can leave more time waiting on CPU experts.

### CPU expert experiments on NVIDIA

All five flags default to off. Set individual flags to `1` before startup.
The T16 paths also apply to other CPU batches that use the same kernels.

- `DSX_T16_BATCH` specializes the 128-point Hadamard transform and peak reduction for multiple tokens.
- `DSX_T16_REUSE` uses compact weight views when two to four tokens share an expert in the two-half integer kernel. The existing grouped kernel already shares decoded weights.
- `DSX_VERIFY_OVERLAP` publishes completed uploads before multi-token verification. Unfinished promotions stay on CPU for this pass.
- `DSX_VERIFY_PLACE` gives repeated expert selections within a batch 0.25 credit after the first selection. This changes future adaptive placement.
- `DSX_VERIFY_BURST` allows twice the usual swap limit after accepting at least three rows, subject to available staging slots and the existing policy 4 cap.

Compare with the same tier seed, cache state, and GPU residency budget. Check both a cold request and repeated requests. Changing placement can change floating-point results.

### Single-token Q-B tensor parallelism

Set `DSX_DECODE_Q_HEADS=24` to assign 24 of the 64 query heads to the auxiliary GPU.
Unset it or use zero for the original path. The opt-in setting requires exactly one
peer GPU, a passing bidirectional peer test, the fused 32768 × 1280 repacked
Q8 query projection with `DSX_Q8_QB_ROTATE=1`, 512-wide heads, 64 rotary
dimensions and no loop adapter. Unsupported configurations fail at startup.

The auxiliary GPU keeps a copy of the assigned rows and scales (637.5 MiB
across 40 layers at 24 heads). Allow an extra 256 MiB of free space at
initialization. The main GPU keeps the full weights for prefill and verification.
The auxiliary stream reads the normalized query input, computes whole heads
including rotation and writes the tail of Q directly into peer memory. The
main stream joins after KV and indexer work. This setting leaves prefill TP
and speculative verification unchanged.
