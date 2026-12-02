# Benchmarks: full tables

Release names follow [VERSIONS.md](../VERSIONS.md). Section headings keep the old build names so existing links keep working; each build section opens with its release name. The current default is 1× v2.5.0; every other section is history, kept for comparison. The README's capability table and charts read [`docs/data/capability.csv`](data/capability.csv).


Every single-Spark (TP=1) build, newest first, then the runs that compared the 1× and 2× setups side by side. The 2×
rows in those runs are kept for reference; the 2× builds have their own tables in
[qwen3.8-flash-next-dgx-spark-tp-2](https://github.com/ursuciprian/qwen3.8-flash-next-dgx-spark-tp-2/blob/main/docs/BENCHMARKS.md).

## Quality gate: pass rule

Every release passes the same gate before it ships. The rule is fixed:

| Check | Pass rule |
|---|---|
| Hardmode (tool-eval-bench `--hardmode`, 88 multi-step tool-use scenarios, T=0, thinking on) | score ≥ 88/100 |
| Fidelity (`scripts/fidelity_probe.py`, 20 tool-call retrievals per depth, 8K / 32K / 64K / 128K) | 20/20 at every depth |
| Stragglers (`scripts/straggler_probe.py`, batches c5 to c16) | none |
| TC-45 (regression test: 1 scenario, 2 points, 5 trials) | reported; 5/5 on every release with a recorded run |

Retries: a fidelity depth that scores 19/20 is rerun on a fresh boot, and the release passes only if the rerun is 20/20 at
every depth. Each retry is listed below with both results. The extra ~245K seeds are reported and not gated.

Retries and partial results so far:

- 1× v2.1.0: one of three ~245K seeds 19/20 (dgx-01); every gated depth 20/20.
- Two-Spark retries are listed in the
  [tp-2 repo](https://github.com/ursuciprian/qwen3.8-flash-next-dgx-spark-tp-2/blob/main/docs/BENCHMARKS.md#quality-gate-pass-rule).

## Boot-to-boot noise and GPU power of the shipped builds (k86, 2026-10-10)

Until k76 most headline values came from one boot, so the spread between boots was not known. k86 booted each shipped
build 3 times and ran the same cells at every boot: 1× v2.2.0 on both Sparks at once (6 boots pooled) and 2× v2.0.0
(3 boots). The README headline now quotes these means.

Cells: llama-benchy task mode, ISL/OSL 2048/512, 3 runs per boot, c1 and c8, at the server defaults (T=1.0, top-p 0.95,
top-k 20, thinking on; "TG defaults") and at T=0 with thinking off ("TG T=0"); the 36-prompt coding probe at T=0,
thinking off, c1 and c8, 3 passes per boot, aggregate output tok/s per pass. sd = standard deviation of the per-boot
means. GPU W = nvidia-smi power.draw at 1 Hz averaged over the cell, GPU only (no CPU, memory, NIC or PSU loss, so not
wall power); the 2× rows add both Sparks. Idle = 120 s with the server up and no requests.

| Setup (boots) | Cell | Mean tok/s | sd between boots | cv % | GPU W | tok/s/W |
|---|---|--:|--:|--:|--:|--:|
| 1× v2.2.0 (6) | idle | | | | 9.7 | |
| 1× v2.2.0 (6) | TG defaults c1 | 60.4 | 3.22 | 5.3 | 24.2 | 2.49 |
| 1× v2.2.0 (6) | TG defaults c8 | 136.7 | 3.30 | 2.4 | 28.9 | 4.73 |
| 1× v2.2.0 (6) | TG T=0 c1 | 72.8 | 2.07 | 2.8 | 25.6 | 2.84 |
| 1× v2.2.0 (6) | TG T=0 c8 | 149.2 | 7.52 | 5.0 | 29.5 | 5.07 |
| 1× v2.2.0 (6) | coding T=0 c1 | 74.9 | 0.31 | 0.4 | 24.3 | 3.09 |
| 1× v2.2.0 (6) | coding T=0 c8 | 192.0 | 1.02 | 0.5 | 26.2 | 7.32 |
| 2× v2.0.0 (3) | idle | | | | 19.5 | |
| 2× v2.0.0 (3) | TG defaults c1 | 86.3 | 2.37 | 2.7 | 49.8 | 1.73 |
| 2× v2.0.0 (3) | TG defaults c8 | 195.3 | 5.12 | 2.6 | 61.4 | 3.18 |
| 2× v2.0.0 (3) | TG T=0 c1 | 108.3 | 3.05 | 2.8 | 52.0 | 2.08 |
| 2× v2.0.0 (3) | TG T=0 c8 | 227.4 | 5.02 | 2.2 | 62.9 | 3.62 |
| 2× v2.0.0 (3) | coding T=0 c1 | 112.8 | 0.02 | 0.0 | 49.6 | 2.28 |
| 2× v2.0.0 (3) | coding T=0 c8 | 317.4 | 1.34 | 0.4 | 58.6 | 5.41 |

What it shows: the coding probe at T=0 repeats within 0.5% between boots; llama-benchy at the server defaults moves
2.4-5.3% between boots, so a single-boot difference below that is noise. Against the single-boot k76 run of the same
2× build, TG defaults c8 differs most (k76 172.2, k86 195.3 ± 5.1); the README now quotes the multi-boot means. Per-Spark rows, per-boot values and the 1 Hz power traces:
[k86 results folder in the tp-2 repo](https://github.com/ursuciprian/qwen3.8-flash-next-dgx-spark-tp-2/tree/main/results/k86-boot-noise-power-20261010-1704/).

## Single Spark v2.5.0: prefill/decode kernel and host-path optimizations (2026-12-02)

Release 1× v2.5.0, the current default.

v2.5.0 = v2.4.0 with four b12x kernel changes (`faacf4bd`, `perf/tp1-v250-kernels` over `a1ad1b69`) and two opt-in vLLM fusion paths (`2c447f57`, `perf/tp1-v250-runtime` over `10d0acc8`):

- `b12x` (`faacf4bd`):
  - Specialized `MTPPrefillBf16GemmKernel` (`tile_n=128`, `stages=3`, `swizzle_group_m=8`, `atom_layout=(4,2,1)`) for prefill (`live_rows > 64`) plus a small-M decode kernel (`tile_m=16`, `tile_n=64`), `fence_view_async_shared()`, and guarded `token_path` read (`13.4×` faster at M=6048, `273.6 → 17.8 ms` in the 16K prefill profile).
  - `_PackedCombineNorm` launch grid swapped to `(streams, tokens, 1)` for L2 `block_output` reuse (`577.1 → 447.4 ms` in the 16K prefill profile).
  - Single-launch Triton `_dequant_mxfp8_kernel` on CUDA (`4.21×` faster, `max_diff=0.0`).
  - `_DYNAMIC_EXTERNAL_ROUTE_PLAN_MAX_ROWS` raised from `256` to `512` so M=40 (`routed_rows=400` at c8) uses the Triton route planner and `max_active_clusters` (4 M=40 dynamic MoE records in plan seed `33d9b32e` upgraded to `triton`, bringing total `triton` dynamic MoE records to 13).
- `vLLM` (`2c447f57`):
  - `VLLM_QWEN38_FUSED_HC_UP=1`: fused Triton Tensor Core `_hc_up_gate_mean_prefill_kernel` + custom op for `M >= 128` outside graph capture (`HC up + gate_mean` `660.2 → 354.3 ms` in the 16K prefill profile).
  - `VLLM_FUSED_SHARED_EXPERT_GATE=1`: fused shared-expert gate sigmoid-multiply kernel (`max_diff=0.0`).
  - `VLLM_PLE_MMAP_STREAM_GATHER` stays off (`0`): an initial pass with it enabled (`1`) showed `+0.8..+2.0 ms` decode step regression at c4 (`M=20`) from `cuLaunchHostFunc` callback wakeup latency; disabling it recovered c4 (`−2.43 ms`) and c8 (`−2.24 ms`) with zero image changes.

Same checkpoint (`03f4a057`, drafter D3), prefix views, and NVFP4/MXFP8 GDN dispatch, with isolated compile cache roots (`VLLM_CACHE_ROOT=/cache/runtime/vllm-b12x-faacf4bd-2c447f57`, `B12X_COMPILE_CACHE_DIR=/cache/runtime/b12x-faacf4bd`) for clean upgrade and rollback.

16K cold prefill profile vs v2.4.0 (`k125p`, Spark 1, 4 chunks): GPU step span `7,316.8 → 6,655.4 ms` (`−661.4 ms`); unprofiled 3-rep TTFT `7.28 → 6.66 s` (`2,251 → 2,461 tok/s`, `+9.3%`).

Release A/B vs v2.4.0 (`k125`, `ctl:1 arm:1 arm:2 ctl:2 ctl:3 arm:3 [arm:4 ctl:4]`, 4v4 = 8 boots on Spark 1, 3v3 = 6 boots on Spark 2, 3 cold prompts per depth and boot):

| Spark | 16K | 64K | 128K |
|---|:---:|:---:|:---:|
| Spark 1 | 2303 → 2538 tok/s (+10.1%, noise 1.0%) | 2139 → 2368 (+10.7%, noise 2.0%) | 1853 → 1992 (+7.5%, noise 1.7%) |
| Spark 2 | 2285 → 2518 (+10.2%, noise 1.6%) | 2151 → 2401 (+11.6%, noise 2.1%) | 1868 → 2024 (+8.4%, noise 1.0%) |

TTFT means across boots: Spark 1 `16K` `7.12 → 6.46 s`, `64K` `30.64 → 27.68 s`, `128K` `70.74 → 65.81 s`; Spark 2 `16K` `7.17 → 6.51 s`, `64K` `30.48 → 27.30 s`, `128K` `70.18 → 64.75 s`.

llama-benchy (T=1, 3 runs per boot), v2.4.0 → v2.5.0 with the boot-level Welch 95% CI:

| Cell | Spark 1 (4v4 boots) | Spark 2 (3v3 boots) |
|---|---|---|
| pp2048 c1 | 1904.5 → 2046.4 t/s (+7.45%, CI [+6.15, +8.75]) | 1901.3 → 2046.3 (+7.62%, CI [+5.02, +10.23]) |
| tg512 c1 | 58.0 → 59.7 (+2.96%, CI [−8.17, +14.08]) | 59.3 → 57.5 (−2.99%, CI [−19.41, +13.44]) |
| tg512 c4 | 114.5 → 113.7 (−0.62%, CI [−5.55, +4.32]) | 118.5 → 113.4 (−4.30%, CI [−15.25, +6.65]) |
| tg512 c8 | 137.5 → 144.1 (+4.79%, CI [−2.90, +12.48]) | 138.9 → 147.0 (+5.88%, CI [−5.26, +17.02]) |

`depth_decode_probe` (`T=0`): Spark 1 `fresh-c1` `+2.83%`, `fresh-c4` `+0.90%` (step `−1.09%`), `fresh-c8` `+2.45%` (step `−1.77%`); Spark 2 `fresh-c1` `+2.68%`, `fresh-c4` `+0.02%` (step `−1.20%`), `fresh-c8` `+1.95%` (step `−3.24%`, better beyond `1.79%` noise). MTP acceptance shift `−0.002..−0.000` (Spark 1) and `−0.020..−0.010` (Spark 2); KV pool `993,754` tokens on all 14 boots; `0` measured plans; `min MemAvailable >= 14.02 GiB`. `RULE=PASS` and `COLD_ALL=PASS` on both Sparks.

Gate (`k125g-1x-v250-gate-20261201`, Spark 2): Hardmode `93/100`, TC-45 `100.0 ± 0.0 / 100` (5/5), stragglers `c5/c6/c7/c8/c12/c16` `0` preemptions, fidelity `20/20` at `8K/32K/64K/128K` plus `128K` seeds `11` & `13`. Booted in `110 s`, loaded AOT, `0` measured plans, `0` tracebacks.

Ship checks (`k125s-1x-v250-ship-check-20261201`, fresh-user cache boots on both Sparks plus `v2.4.0` rollback check): Spark 1 up in `216 s`, Spark 2 up in `236 s` (`110–141 s` subsequent warm boots), `Directly load AOT compilation`, `0` measured plans, `303` plan records (`13` `triton`), `pong` OK, rollback to `v2.4.0` clean (`0` errors, `0` measured plans). Digest `sha256:7f3061b35f0774d554791677c45f6becb8914a5605025ab2678cbb289a600ca0`.

Raw files: [`results/k125-1x-v250-abba-20261201/`](../results/k125-1x-v250-abba-20261201/), [`results/k125g-1x-v250-gate-20261201/`](../results/k125g-1x-v250-gate-20261201/), [`results/k125p-1x-v250-prefill-profile-20261201/`](../results/k125p-1x-v250-prefill-profile-20261201/), [`results/k125s-1x-v250-ship-check-20261201/`](../results/k125s-1x-v250-ship-check-20261201/).

## Single Spark v2.4.0: HC down projection BF16 path and GDN prefill views (2026-10-16)

Release 1× v2.4.0 (default from 2026-10-16 to 2026-12-02). No old build name.

v2.4.0 = v2.3.0 with two prefill changes. Each won its own A/B against v2.3.0 first (k100ab, k101s); k103 then measured
them together.

- b12x a1ad1b69 (`exp/k100-hc-a16-bf16`, on b45fe867). The hyperconnection down projection (K10240 to N336) is served by
  the A16 kernel (BF16 activations, plan record a16 n128 k64 s1), which only has 16-row M tiles and dequantizes the
  3.4 MB weight again for every 16 rows. Prefill calls of 1264 rows or more outside graph capture now run one exact
  BF16 dequantization of the weight plus one BF16 GEMM with FP32 accumulation. Decode, smaller calls, graph capture and
  every other shape keep the A16 kernel; plan records and plan population do not change. On identical captured inputs
  (k100 probe) a call at M 6048 takes 0.86 ms instead of 1.92 ms, and the outputs at 1264 rows and more are bit-equal
  to the A16 kernel's.
- GDN prefill views (`VLLM_GDN_PREFILL_VIEWS=1`, six files of vLLM `10d0acc8` over 5dad364d). When a step has no
  speculative rows, the GDN layer reads its projections as views and writes its output rows in place, instead of
  gathering rows by token index and scattering the output back. Graph capture keeps the gathers. The GPU tests (k101)
  found the views path bit-identical to the gather path. GDN data-movement kernels per cold 16K prompt: −389 ms on
  Spark 1 and −388 ms on Spark 2 (k103 profile of one cold prompt per side).

Same checkpoint (`03f4a057`, drafter D3), flags and env otherwise, plus a compile cache root of its own (below).

Cold prefill against v2.3.0 (k103-1x-prefill-combo-ab, ctl arm arm ctl ctl arm arm ctl on both Sparks, 4 boots per
side, 3 cold prompts per depth and boot):

| Spark | 16K | 64K | 128K |
|---|:---:|:---:|:---:|
| Spark 1 | 2132 → 2306 tok/s (+8.2%, noise 1.1%) | 1998 → 2133 (+6.8%, noise 1.0%) | 1768 → 1872 (+5.9%, noise 1.0%) |
| Spark 2 | 2129 → 2300 (+8.1%, noise 1.0%) | 2020 → 2162 (+7.0%, noise 1.0%) | 1764 → 1873 (+6.2%, noise 1.0%) |

TTFT on Spark 1, means of 4 boots: 16K 7.69 → 7.10 s, 64K 32.80 → 30.72 s, 128K 74.14 → 70.00 s.

llama-benchy (T=1, 3 runs per boot, 4 boots per side), v2.3.0 → v2.4.0 with the boot-level Welch 95% CI:

| Cell | Spark 1 | Spark 2 |
|---|---|---|
| pp2048 c1 | 1797 → 1916 t/s (+6.59%, CI [+5.26, +7.91]) | 1805 → 1919 (+6.29%, CI [+5.15, +7.43]) |
| tg512 c1 | 58.0 → 58.4 (+0.73%, CI [−6.91, +8.38]) | 55.9 → 56.3 (+0.83%, CI [−2.79, +4.45]) |
| tg512 c4 | 113.0 → 113.9 (+0.83%, CI [−6.61, +8.26]) | 110.9 → 113.3 (+2.18%, CI [−2.23, +6.59]) |
| tg512 c8 | 136.1 → 136.2 (+0.05%, CI [−5.06, +5.16]) | 136.0 → 142.6 (+4.85%, CI [−0.72, +10.42]) |

The T=0 probe cells fresh c1/c4/c8 are inside noise on both Sparks, MTP acceptance per draft position moves by +0.001
to +0.008, and the KV pool is 993,754 tokens on every boot. No CI lies wholly below −1% (the k103 rule), so RULE=WIN.

c1 decode recheck of the views flag alone (k105-1x-gdn-views-c1-recheck, same image, recipe and cache, flag 0 vs 1,
6 boots per side per Spark): paired c1 decode +0.64% (CI [−1.02, +2.29]) on Spark 1 and +1.65% (CI [+0.08, +3.21]) on
Spark 2; llama-benchy tg512 c1 −1.94% (CI [−6.84, +2.96]) and −0.81% (CI [−4.35, +2.74]). It checked a −5.91% tg512 c1
cell of k101s on Spark 1; with the flag as the only change it did not come back. PASS.

Gate (k103g-1x-combo-gate, one boot per Spark of the test image: tools on one, long-context retrieval on the other):
hardmode 92, TC-45 100, stragglers c7/c8/c12/c16 0 preemptions, fidelity 20/20 at 8k/32k/64k/128k plus two more 128k
seeds. Both boots loaded the AOT cache, measured 0 b12x plans and logged the views path.

Image and compile cache: the release image is the k103 test image (CI build-b12x-overlay on the v2.3.0 image: b12x
a1ad1b69 and the vLLM `10d0acc8` files) plus one layer with the torch AOT cache of the k103 arm boots (keys 246a576d,
5af689ee, f5d573a4). These keys are the same as v2.3.0's, because the key covers neither the b12x build nor these vLLM
files, but the artifacts are not: v2.3.0's artifacts under the same keys would compile again (new vLLM files) or fail
(k95: new b12x). The recipe sets `VLLM_CACHE_ROOT=/cache/runtime/vllm-b12x-a1ad1b69-10d0acc8` and seeds the image's
AOT cache there. The plan seed `33d9b32e` (303 records) is v2.3.0's; v2.4.0 adds no plan record.

Ship check (k106s-1x-ship-check, plain `sparkrun run` of the release recipe on Spark 1 after moving the plan file and
the new compile cache root out of the runtime cache): up in 256 s, AOT loaded from the image with no compile (2 loads from the new root), 0
b12x plans measured, 303 plan records, views path on, KV pool 993,754 tokens. T=0 fresh-c8 acceptance per draft position
0.856/0.707/0.580/0.467 (k103 arm 0.849/0.700/0.577/0.464); llama-benchy pp2048 c1 1901.5 (−0.7% against the k103
arm, band 1.0%), tg512 c1 60.7, tg512 c8 144.3 tok/s. The release image keeps all 104 layers of the test image and
the same vLLM and b12x code; Spark 2 pulled it from ghcr with the same Id. Image digest `sha256:30fe678ed7ae5d4deb277be137497bcf597e46e829471b7bed24edd4294a84f1`. Results:
[`results/k106s-1x-ship-check-20261016-1819/`](../results/k106s-1x-ship-check-20261016-1819/).

Raw files: [`results/k103-1x-prefill-combo-ab-20261016-1206/`](../results/k103-1x-prefill-combo-ab-20261016-1206/),
[`results/k105-1x-gdn-views-c1-recheck-20261016-1507/`](../results/k105-1x-gdn-views-c1-recheck-20261016-1507/),
[`results/k103g-1x-combo-gate-20261016-1641/`](../results/k103g-1x-combo-gate-20261016-1641/),
[`results/k100-1x-hc-a16-bf16-20261015-2035/`](../results/k100-1x-hc-a16-bf16-20261015-2035/),
[`results/k100ab-1x-hc-a16-bf16-ab-20261015-2047/`](../results/k100ab-1x-hc-a16-bf16-ab-20261015-2047/),
[`results/k101s-1x-gdn-prefill-views-ab-20261015-1600/`](../results/k101s-1x-gdn-prefill-views-ab-20261015-1600/).

## Single Spark v2.3.0: b12x large-row MXFP8 tile fix (2026-10-13)

Release 1× v2.3.0, the default from 2026-10-13 to 2026-10-16. No old build name.

v2.3.0 = v2.2.0 on b12x b45fe867 (`fix/pf-large-m-regime`, base 21e0b201): a packed MXFP8 declaration of 4096+ rows with
K >= 4096 and N > 1536 (the max_num_batched_tokens capacity regime of GDN out_proj and attention o_proj, K6144 N2560)
lowers to 128x128/BK64 without the large-M unroll on low-SM parts, and a 4095-row regime keeps the v2.2.0 plan for every
live M below 4096. Decode and prefill chunks below 4096 rows run the v2.2.0 kernels. Same checkpoint (`03f4a057`, drafter
D3), flags and env, plus `--enable-prompt-tokens-details` (the usage field reports cached prompt tokens) and a compile
cache root of its own (below).

Cold prefill against v2.2.0 (k90-1x-tile-fix, ctl arm arm ctl on both Sparks, 3 cold prompts per depth and boot,
noise 1.0%):

| Spark | 16K | 64K | 128K |
|---|:---:|:---:|:---:|
| Spark 1 | 2090 → 2125 tok/s (+1.7%) | 1978 → 2008 (+1.6%) | 1721 → 1761 (+2.3%) |
| Spark 2 | 2086 → 2129 (+2.0%) | 1988 → 2028 (+2.0%) | 1734 → 1769 (+2.0%) |

Decode (k90b-1x-tile-fix-decode-recheck, 4 boots per side per Spark, ctl arm arm ctl ctl arm arm ctl): llama-benchy
pp2048 c1, tg512 c1 and tg512 c8 FLAT on both Sparks; the largest difference is tg512 c1 −2.44% on Spark 1 (noise 8.16%,
boot-level 95% CI [−6.60, +1.71]); no CI lies entirely below zero.

Gate (k95 tools on Spark 1, k95f long-context retrieval on Spark 2, both on a fresh-user boot of the release image):
hardmode 91, TC-45 100, stragglers c5-c16 0 preemptions, fidelity 20/20 at 8k/32k/64k/128k plus 128k seeds 11 and 13.

Fresh-user boots (a new sparkrun HOME with an empty runtime cache, plain `sparkrun run`): 304 s and 307 s on Spark 1, 521 s
on Spark 2 including ~4 min in which sparkrun copied the image from Spark 1; torch AOT loaded from the image, 0 b12x plans
measured, plan `33d9b32e` at 303 records. llama-benchy on the k95 boot (3 runs): pp2048 c1 1791, tg512 c1 56.3, tg512 c8
137.2 tok/s (k90b tile-fix arm: 1773 to 1789, 57.5 to 57.9, 135.4 to 136.2).

Upgrade path: the first candidate kept vLLM's default compile cache root and failed on a v2.2.0 runtime cache (k95). Both
builds compute the same torch AOT keys, because the b12x build is not part of the key, and the v2.2.0 graphs hold b12x
plan handles that point at other plans in the new b12x: `ValueError: plan belongs to moe.decode, not
norm.hyperconnection`. The release recipe sets `VLLM_CACHE_ROOT=/cache/runtime/vllm-b12x-b45fe867` and seeds the image's
AOT cache there. k95b: fresh boot 307 s and warm; upgrade boot on my v2.2.0 runtime cache 197 s, AOT from the new root,
no error (its plan file already had the 303rd record, added by the failed k95 boot; a v2.2.0 user starts from 302
records and b12x measures that one plan once, which I did not time); the v2.2.0 recipe booted right after in 162 s (its own artifacts, no error). Logits of the fresh and the upgrade
boot: identical greedy tokens, top-5 logprob differences inside the self-noise of two captures on one boot.

Raw files: [`results/k95-1x-ship-check-20261013-0937/`](../results/k95-1x-ship-check-20261013-0937/),
[`results/k95f-1x-ship-check-fidelity-20261013-0937/`](../results/k95f-1x-ship-check-fidelity-20261013-0937/),
[`results/k95b-1x-cache-root-check-20261013-1020/`](../results/k95b-1x-cache-root-check-20261013-1020/),
[`results/k90-1x-tile-fix-20261011-2132/`](../results/k90-1x-tile-fix-20261011-2132/),
[`results/k90b-1x-tile-fix-decode-recheck-20261012-1900/`](../results/k90b-1x-tile-fix-decode-recheck-20261012-1900/).

## Single Spark v2.2.0: MTP drafter D3 (2026-10-10)

Release 1× v2.2.0, the default from 2026-10-10 to 2026-10-13.

v2.2.0 = v2.1.0 with the dense BF16 `mtp.*` tensors retrained again (drafter D3 = refit run 3a, 1x #7). Checkpoint
`ursuciprian/Qwen3.8-Flash-Next-NVFP4-GDN-MSE` @ `03f4a057` (v2.1.0: `16c9bd54`); only
`model-00034-of-00036.safetensors` differs, and inside it only the retrained `mtp.*` tensors. Training: initialized
from D1, one pass over 10.66M anchors (D1's 896,564, about 7.35M tokens of newly generated own outputs and 230 earlier
responses over 4096 tokens that D1's capture skipped), 1,208 steps of about 8,200 anchors, learning rate 2e-5 decaying
linearly towards 2e-6, the same loss, held-out set and fp8 drafter KV emulation as D1.

Offline acceptance per draft position on the held-out set (vLLM's cumulative rate), D1 → D3:

| Category | T | pos 1 | pos 2 | pos 3 | pos 4 | pos 5 | pos 6 | tokens/step at 4 drafts |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| all | 0 | 0.905 → 0.911 | 0.797 → 0.810 | 0.699 → 0.718 | 0.614 → 0.640 | 0.542 → 0.574 | 0.480 → 0.517 | 4.015 → 4.079 |
| all | 1 | 0.876 → 0.885 | 0.713 → 0.733 | 0.551 → 0.581 | 0.409 → 0.446 | 0.294 → 0.334 | 0.206 → 0.245 | 3.548 → 3.643 |
| agentic | 0 | 0.860 → 0.868 | 0.716 → 0.732 | 0.590 → 0.615 | 0.488 → 0.516 | 0.410 → 0.443 | 0.351 → 0.385 | 3.655 → 3.731 |
| chat | 0 | 0.827 → 0.834 | 0.643 → 0.656 | 0.502 → 0.514 | 0.393 → 0.407 | 0.315 → 0.330 | 0.257 → 0.272 | 3.365 → 3.410 |
| code | 0 | 0.944 → 0.951 | 0.870 → 0.884 | 0.792 → 0.815 | 0.717 → 0.749 | 0.646 → 0.688 | 0.580 → 0.630 | 4.324 → 4.399 |
| math | 0 | 0.968 → 0.973 | 0.917 → 0.924 | 0.853 → 0.870 | 0.785 → 0.808 | 0.714 → 0.747 | 0.645 → 0.688 | 4.522 → 4.575 |
| tools | 0 | 0.924 → 0.927 | 0.831 → 0.836 | 0.735 → 0.746 | 0.655 → 0.666 | 0.586 → 0.598 | 0.531 → 0.544 | 4.145 → 4.174 |

Live screen: k56c-refit-run3 (Thunderdome, one arm per Spark, D1 control and D3 arm booted alternately, 2 boots per
side, every cell) and k56d-refit-run3-confirm (4 more boots per side per Spark, ABBA twice, only the cells k56c left in
doubt: probe fresh c8, llama-benchy pp2048 c1 and tg512 c1/c8 with 5 runs per boot), pooled to 6 boots per side per
Spark. Same image and snapshot for both; noise band as in Thunderdome (at least 1%; for llama-benchy the control's
spread over all 6 boots). Acceptance per draft position, T=0 probe cells pooled:

| Spark | pos 1 | pos 2 | pos 3 | pos 4 |
|---|:---:|:---:|:---:|:---:|
| dgx-01 | 0.849 → 0.860 | 0.699 → 0.720 | 0.575 → 0.598 | 0.472 → 0.498 |
| dgx-02 | 0.852 → 0.857 | 0.703 → 0.717 | 0.578 → 0.596 | 0.474 → 0.493 |

| Cell | dgx-01 | dgx-02 |
|---|:---:|:---:|
| probe fresh c1 (k56c only) | +1.51% (3.25%) | +1.62% (8.29%) |
| probe fresh c4 (k56c only) | +3.44% (2.36%) | +1.93% (4.77%) |
| probe fresh c8 | +3.26% (1.01%) | +1.30% (2.76%) |
| probe 16K c4 (k56c only) | +4.63% (2.51%) | +1.98% (3.93%) |
| probe counting c8 (k56c only) | +0.66% (1.01%) | +1.04% (1.90%) |
| 16K c8 wall time (k56c only) | +0.41% (1.00%) | +0.42% (1.00%) |
| llama-benchy pp2048 c1 | +0.46% (2.86%), 1799.1 → 1807.4 t/s | −0.67% (4.53%), 1813.0 → 1800.8 t/s |
| llama-benchy tg512 c1 | +0.66% (11.04%), 57.7 → 58.1 t/s | +2.95% (10.23%), 57.8 → 59.5 t/s |
| llama-benchy tg512 c8 | +1.22% (8.74%), 131.0 → 132.6 t/s | +2.29% (8.78%), 132.7 → 135.8 t/s |

Beyond the noise band: dgx-01 fresh c4, fresh c8 and 16K c4. Pooled verdict: dgx-01 PROMOTE, dgx-02 no cell beyond noise either way; no cell worse
beyond noise on either Spark. In k56c alone (2 boots) dgx-01 tg512 c8 read −3.79% (noise 3.05%); with 6 boots per
side it is +1.22%, and the boot-level 95% interval of every llama-benchy cell contains zero on both Sparks. Every
boot logged 0 measured b12x plans and the same KV pool (993,754 tokens). Gate (k56c): hardmode 93, TC-45 100,
fidelity 20/20 at 8k/32k/64k/128k plus 128k seeds 11 and 13 at 20/20, stragglers c8/c12/c16 with 0 preemptions,
min MemAvailable 13.89 GiB. Raw files:
[`results/thunderdome-k56c-20261009-1421/`](../results/thunderdome-k56c-20261009-1421/),
[`results/thunderdome-k56d-20261009-2029/`](../results/thunderdome-k56d-20261009-2029/).

Shipped image check (k79-1x-d3-ship-check, one boot on dgx-01 from the HF cache with the seed entries removed): seed
HIT, 0 measured b12x plans, AOT loaded from the image, 72 MXFP8 copies, served shard 34 = the D3 shard (sha256
`4d982c2a`). Its fresh c8 acceptance (no warm-up request before the probe) read 0.851 / 0.688 / 0.562 / 0.462, below
every k56c/k56d D3 boot at positions 2-3, so the job failed its drafter check. The served shards turned out to be the
same 36 files on disk as k56c/k56d's arm, with identical config files, tensors and engine configuration.

D3 vs D1 on the published stack (k80-1x-d3-hf-ab): v2.2.0 against v2.1.0, both from their HF revisions and published
images, ctl/arm/arm/ctl twice per Spark (4 boots per side), warm-up, T=0 fresh c4 and c8 probes, llama-benchy at 5
runs per boot. Acceptance per draft position, probes pooled:

| Spark | pos 1 | pos 2 | pos 3 | pos 4 |
|---|:---:|:---:|:---:|:---:|
| dgx-01 | 0.841 → 0.852 | 0.683 → 0.704 | 0.554 → 0.577 | 0.445 → 0.469 |
| dgx-02 | 0.841 → 0.854 | 0.683 → 0.705 | 0.552 → 0.578 | 0.444 → 0.470 |

| Cell | dgx-01 | dgx-02 |
|---|:---:|:---:|
| probe fresh c4 | +1.79% (2.19%) | +2.60% (2.36%) |
| probe fresh c8 | +2.10% (1.84%) | +2.01% (2.21%) |
| llama-benchy pp2048 c1 | −0.09% (1.06%), 1795.0 → 1793.5 t/s | −0.22% (1.73%), 1806.9 → 1802.9 t/s |
| llama-benchy tg512 c1 | +7.94% (9.63%), 55.5 → 59.9 t/s | +1.73% (8.95%), 56.5 → 57.5 t/s |
| llama-benchy tg512 c8 | +3.41% (6.01%), 131.8 → 136.3 t/s | +3.75% (4.36%), 132.2 → 137.1 t/s |

Beyond the noise band: fresh c8 on dgx-01 and fresh c4 on dgx-02; no cell worse on either Spark. The acceptance gain
matches k56c/k56d (+0.021 to +0.027 at positions 2-4), so the k79 boot was a low reading, not a different drafter.
Every boot logged 0 measured plans and the same KV pool. On dgx-02 the v2.2.0 boots log 19 TritonBundler "Failed to
reload cubin" warnings each (the image's compile cache was built on dgx-01); the first such boot took 277 s, later
ones 147 s like the control. A new host pays that recompile once, on its first boot.
Image
`tp1-d3-hf-20261010-21e0b201-5dad364d-warm` (also `1x-v2.2.0`), digest
`sha256:1c191c0a5f816750145e19e104ed812e9b3e63148b00fac901892f310a96a438`, CI run 38033947121 of build-b0-warm.
Its llama-benchy coding grid (k79 check boot, depth 0, 3 runs): tg512 61.8 t/s at c1 and 136.9 t/s at c8.

## Single Spark v3e: retrained MTP drafter (2026-10-08)

Release 1× v2.1.0 (old name v3e), replaced by v2.2.0 on 2026-10-10.

v3e = v3d with the 24 dense BF16 `mtp.*` tensors retrained (#97 refit run 1). Checkpoint
`ursuciprian/Qwen3.8-Flash-Next-NVFP4-GDN-MSE` @ `16c9bd54` (v3d: `244cb6fe`); only `model-00034-of-00036.safetensors`
differs. Training: 72 optimizer steps of 8192 anchors (0.66 epoch) on about 3.5M tokens of v3d's own outputs (1,466
training documents, 896,564 anchors; 70 held-out documents, 64,425 anchors), KL to the served target's top-20 at 6
chained draft depths, learning rate 2e-5 after a 20-step warm-up, fp8 drafter KV emulated as served. Drafter experts
and the 131,072-id draft head stay at the served NVFP4 values.

Offline acceptance per draft position on the held-out set (vLLM's cumulative rate), v3d → v3e:

| Category | T | pos 1 | pos 2 | pos 3 | pos 4 | pos 5 | pos 6 | tokens/step at 4 drafts |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| all | 0 | 0.878 → 0.905 | 0.750 → 0.797 | 0.635 → 0.699 | 0.534 → 0.614 | 0.449 → 0.542 | 0.377 → 0.480 | 3.797 → 4.015 |
| all | 1 | 0.853 → 0.876 | 0.680 → 0.713 | 0.514 → 0.551 | 0.372 → 0.409 | 0.260 → 0.294 | 0.177 → 0.206 | 3.419 → 3.548 |
| agentic | 0 | 0.824 → 0.860 | 0.660 → 0.716 | 0.527 → 0.590 | 0.420 → 0.488 | 0.340 → 0.410 | 0.278 → 0.351 | 3.431 → 3.655 |
| chat | 0 | 0.793 → 0.827 | 0.587 → 0.643 | 0.434 → 0.502 | 0.323 → 0.393 | 0.245 → 0.315 | 0.186 → 0.257 | 3.136 → 3.365 |
| code | 0 | 0.924 → 0.944 | 0.830 → 0.870 | 0.729 → 0.792 | 0.631 → 0.717 | 0.540 → 0.646 | 0.457 → 0.580 | 4.114 → 4.324 |
| math | 0 | 0.954 → 0.968 | 0.883 → 0.917 | 0.794 → 0.853 | 0.705 → 0.785 | 0.617 → 0.714 | 0.536 → 0.645 | 4.335 → 4.522 |
| tools | 0 | 0.897 → 0.924 | 0.775 → 0.831 | 0.669 → 0.735 | 0.574 → 0.655 | 0.492 → 0.586 | 0.429 → 0.531 | 3.914 → 4.145 |

Live screen (k56): Thunderdome, one arm per Spark (dgx-01, dgx-02), v3d control and v3e arm booted alternately, 2
passes, T=0 probe cells plus llama-benchy (T=1, 2 runs). Noise band = the cell's control boot-to-boot spread, at least
1%. Acceptance per draft position, T=0 probe cells pooled:

| Spark | pos 1 | pos 2 | pos 3 | pos 4 |
|---|:---:|:---:|:---:|:---:|
| dgx-01 | 0.819 → 0.856 | 0.661 → 0.713 | 0.535 → 0.593 | 0.431 → 0.489 |
| dgx-02 | 0.818 → 0.854 | 0.666 → 0.708 | 0.539 → 0.589 | 0.438 → 0.488 |

| Cell | dgx-01 | dgx-02 |
|---|:---:|:---:|
| probe fresh c1 | +5.66% (4.73%) | +2.84% (8.54%) |
| probe fresh c4 | +4.88% (3.05%) | +7.90% (2.82%) |
| probe fresh c8 | +6.79% (3.56%) | +8.08% (2.61%) |
| probe 16K c4 | +5.47% (3.65%) | +5.74% (3.23%) |
| probe counting c8 | +1.19% (1.00%) | −0.11% (2.77%) |
| 16K c8 wall time | +2.86% (1.00%) | +2.04% (1.00%) |
| llama-benchy pp2048 c1 | +0.01% (1.00%), 1819.0 → 1819.2 t/s | −0.89% (2.02%), 1833.2 → 1816.9 t/s |
| llama-benchy tg512 c1 | +4.31% (7.55%), 53.2 → 55.5 t/s | +1.60% (10.26%), 58.1 → 59.0 t/s |
| llama-benchy tg512 c8 | +3.68% (4.85%), 124.9 → 129.5 t/s | +1.20% (3.58%), 130.7 → 132.3 t/s |

Verdict PROMOTE on both Sparks. Gate (both Sparks): hardmode 91, TC-45 100, fidelity 20/20 at 8k/32k/64k/128k
(~245k seeds: dgx-01 one seed 19/20, 119/120 overall; dgx-02 120/120), stragglers c8/c12/c16 with 0 preemptions, min
MemAvailable 13.92 GiB. Raw files:
[`results/thunderdome-k56-20261007/`](../results/thunderdome-k56-20261007/).

Shipped image check (hfship, one boot on dgx-01 from the HF cache with the seed entries removed): seed HIT, drafter
REFIT, fresh c4 acceptance 0.846 / 0.691 / 0.566 / 0.462. Its llama-benchy coding grid gives tg512 56.9 t/s at c1 and
132.9 t/s at c8 (depth 0). Raw files: [`results/tp1-v3e-hf-20261008/`](../results/tp1-v3e-hf-20261008/).

## Single Spark v3d (2026-10-05)

Release 1× v2.0.0 (old name v3d), the default from 2026-10-06 to 2026-10-08.

Recipe `qwen3.8-flash-next-1x-dgx-spark` (one GB10, TP=1), image
`ghcr.io/ursuciprian/spark-vllm-b12x:tp1-v3d-hf-20261005-21e0b201-5dad364d-warm`
(digest `sha256:81ac7975869814102843b4ca58e5ea219c3e938518b8f87d1a6fbb6edd89ede2`), checkpoint
[`ursuciprian/Qwen3.8-Flash-Next-NVFP4-GDN-MSE`](https://huggingface.co/ursuciprian/Qwen3.8-Flash-Next-NVFP4-GDN-MSE)
@ `244cb6fe` (weights identical to the first upload `f35e321b`; only the model card changed).

The checkpoint is `local-inference-lab/Qwen3.8-Flash-Next-NVFP4` @ `7c4f1bc1` with one change: the GDN `in_proj_qkv`,
`in_proj_z` and `out_proj` weights of all 36 GDN layers are requantized from the BF16 base to weight-only NVFP4, with a
per-block MSE scale search. Every other tensor is byte-identical to the base.

v3d = v3c + `VLLM_B12X_NVFP4_MXFP8_MIN_TOKENS=41`:

- Each of those layers also holds the base checkpoint's MXFP8 weights, read from shard 35 of `7c4f1bc1`. The recipe
  fetches that shard before the server starts if the HF cache does not have it.
- Calls of 41 or more rows (prefill) use the MXFP8 copy; decode steps (at most 8 × 5 = 40 rows) use NVFP4.
- The copy costs about 1.1 GiB.

Versions: vLLM `exp/v3d` (= `exp/v3c` 50330171 + the dispatch), b12x 21e0b201.

The bench below booted the same checkpoint files from a local snapshot path, sha256 identical to the HF repo for all
49 checkpoint files. It used image `tp1-v3d-20261005-21e0b201-5dad364d-warm` (digest `sha256:32012ffd…`).

The b12x plan and the torch compile key include the model path, so the published image is seeded from boots of the
recipe as committed, at HF snapshot 244cb6fe:

- The cold boot loaded the re-keyed plan, compiled without autotuning and took 337 s.
- A boot of the published image, with those cache entries removed from the runtime cache, loaded them from the image
  and took 171 s. All 72 MXFP8 copies loaded.
- Quick llama-benchy cells on that boot (one run of 3, T=1): pp2048 c1 1,757, tg512 c1 55.6 ± 3.4, c8 125.5 ± 6.1.
  Accept/draft was 0.55–0.56 (0.58–0.63 in the grid below). Single cells of this grid vary by up to ~10% between
  runs. A CPU requant job ran on the other Spark at the same time.

Files: [`hf-seed-check/`](../results/tp1-v3d-20261005/hf-seed-check/). The shard-35 fetch was checked separately on
an empty HF cache inside the image, and it downloaded the two files byte-identical to `7c4f1bc1`.

Raw files: [`results/tp1-v3d-20261005/`](../results/tp1-v3d-20261005/) (gate, screen) and
[`bench/`](../results/tp1-v3d-20261005/bench/) (every table below; one boot on dgx-01).

**Coding**: llama-benchy `--prompt-mode task`, 2048 new prompt tokens, up to 512 out, thinking on, temperature 1.0 /
top-p 0.95 / top-k 20, prefix caching, 3 runs, one boot. Total tok/s, mean ± sd over runs.

| depth | test | c1 | c2 | c4 | c8 |
|---|---|---|---|---|---|
| 0 | pp2048 | 1788 ± 5 | 1976 ± 100 | 2095 ± 29 | 2202 ± 11 |
| 0 | tg512 | 59.8 ± 4.6 | 80.2 ± 2.7 | 111.4 ± 0.8 | 139.5 ± 2.9 |
| 16k | ctx_pp (fill) | 2088 ± 50 | 2075 ± 55 | 2161 ± 22 | 2174 ± 17 |
| 16k | pp2048 | 1056 ± 10 | 1142 ± 3 | 1178 ± 46 | 1262 ± 0 |
| 16k | tg512 | 62.6 ± 7.4 | 80.5 ± 5.6 | 101.4 ± 5.9 | 111.0 ± 1.2 |

Tokens per step 3.1–3.5 (accept/draft 0.53–0.63). Against the v3c grid: tg512 c1 51.8 → 59.8, c4 95.3 → 111.4,
c8 125.1 → 139.5. Prefill cells are 0–5% lower than in the v3c grid; single cells of this grid vary by up to ~10%
between runs, and the paired screen measured pp2048 c1 at −0.9% (noise 1.0%).

**High-acceptance**: counting (T=0, thinking off, 5 rounds per level, every round saved) and copy-heavy (3 rounds per
task count, low effort). The v3c copy-heavy row was rerun in the same window on the other Spark, with the shipped v3c
recipe.

| workload | c1 | c2 | c4 | c8 | tokens/step |
|---|---|---|---|---|---|
| counting, max of 5 rounds | 84.8 | 154.9 | 239.8 | 377.8 | 4.82–5.00 per round |
| counting, median of 5 rounds | 83.0 | 145.1 | 235.3 | 368.3 | |
| copy-heavy, max of 3 rounds | 80.8 | 132.0 | 188.5 | 281.5 | 4.90–4.96 |
| copy-heavy, v3c same window | 74.8 | 122.3 | 189.6 | 268.4 | 4.91–4.96 |

Copy-heavy at 3/5/6/7 tasks: v3d 156.3 / 211.0 / 224.9 / 258.7, v3c 143.8 / 203.2 / 218.5 / 246.0.

**llm-inference-bench** (decode 30 s per cell, server default sampling), aggregate tok/s (tokens per step):

| ctx | c1 | c4 | c8 |
|---|---|---|---|
| 0 | 47.4 (2.63) | 116.6 (2.99) | 173.4 (3.14) |
| 16K | 51.2 (2.85) | 112.6 (2.95) | 191.5 (3.45) |
| 64K | 56.9 (3.21) | 111.8 (2.89) | 179.5 (3.27) |

Standalone prefill 8K / 16K / 32K / 64K / 128K: 2,137 / 2,182 / 2,147 / 2,066 / 1,880 tok/s, 0.9–1.2% below v3c
(2,157 / 2,209 / 2,174 / 2,085 / 1,899). hotel-lights x8: 6/8. The KV pool is 14 GiB as in v3c, 993,754 tokens. Lowest
MemAvailable 13.30 GiB over the run, with 0 preemptions.

**Screen vs v3c** (one Spark, boots in the order v3c, v3d, v3d, v3c, T=0 probes; noise is the cell's own band).
Report: [`screen-v3d-c41-vs-v3c.txt`](../results/tp1-v3d-20261005/screen-v3d-c41-vs-v3c.txt).

| cell | change | noise |
|---|---|---|
| fresh c1 | +7.9% | 8.1% |
| fresh c4 | +2.2% | 3.0% |
| fresh c8 | +4.4% (CI +2.5, +6.3) | 1.9% |
| 16K c4 | +5.9% (CI +2.9, +8.8) | 3.0% |
| counting c8 | +7.8% (CI +6.2, +9.3) | 2.1% |
| 16K c8, wall time per run | 127 / 127 s -> 126 / 126 s | |
| pp2048 c1 | -0.9% | 1.0% |
| tg512 c1 / c8 | 50.0 -> 59.7 (+19.3%) / +3.9% | 4.3% / 5.1% |

Acceptance per draft position: v3c 0.820 / 0.667 / 0.544 / 0.442, v3d 0.816 / 0.667 / 0.540 / 0.440. The weights
change, so there is no output identity check. Logprobs vs v3c: mean |Δ| 0.034–0.048, self-noise 0.033–0.042.

A second arm on the other Spark served calls of up to 127 rows from NVFP4 (cutoff 128). It lost 2.3% on pp2048
(noise 1.0%) and was dropped ([report](../results/tp1-v3d-20261005/screen-v3d-c128-vs-v3c.txt)).

**Quality gate**:

- hardmode 91/100 (v3c 93; run-to-run band 86-93), TC-45 100/100.
- Fidelity 20/20 at 8k/32k/64k/128k, plus 128k seeds 11 and 13 at 20/20.
- Batch stragglers c8/c12/c16: 0 preemptions, 3.98-3.99 accepted per 4 drafts.
- Min MemAvailable 14.51 GiB (dgx-01) / 14.04 GiB (dgx-02).

Files: `gate-*` in the results directory.

## Single Spark v3c (2026-10-05)

Release 1× v1.3.0 (old name v3c), history.

Recipe `qwen3.8-flash-next-1x-dgx-spark` (one GB10, TP=1), image
`ghcr.io/ursuciprian/spark-vllm-b12x:tp1-v3c-20261005-21e0b201-50330171-warm`
(digest `sha256:ba140406cabf0fbbbd13d0f605c42881c2442079619aa2fa7297eed2e0e31bff`), checkpoint revision `7c4f1bc1`.
v3c = v3b + `VLLM_GDN_SHARED_PREFILL_STAGING=1` (one GDN prefill staging buffer for all 36 GDN layers, frees ~8.8 GiB)
+ `VLLM_GDN_COMPACT_RECORDS=1` (MTP draft-step GDN records in a 4.3 MiB per-layer side buffer; a request holds 37 GDN
state blocks instead of 185) + KV pool 14 GiB (993,754 tokens; v3b 6 GiB, 379,362 tokens). vLLM `exp/v3c` 50330171,
b12x 21e0b201. The image carries the torch compile cache for the compact-records compile key; a boot from the published
image with those cache entries removed loaded them from the image (186 s to healthy).
Raw files: [`results/tp1-v3c-20261005/`](../results/tp1-v3c-20261005/) (gate, screen) and
[`bench/`](../results/tp1-v3c-20261005/bench/) (every table below; one boot on dgx-01).

**Coding**: llama-benchy `--prompt-mode task`, 2048 new prompt tokens, up to 512 out, thinking on, temperature 1.0 /
top-p 0.95 / top-k 20, prefix caching, 3 runs, one boot. Total tok/s, mean ± sd over runs.

| depth | test | c1 | c2 | c4 | c8 |
|---|---|---|---|---|---|
| 0 | pp2048 | 1799 ± 7 | 2034 ± 87 | 2097 ± 11 | 2197 ± 23 |
| 0 | tg512 | 51.8 ± 1.0 | 80.3 ± 2.8 | 95.3 ± 1.9 | 125.1 ± 13.5 |
| 16k | ctx_pp (fill) | 2142 ± 12 | 2175 ± 11 | 2229 ± 5 | 2215 ± 0 |
| 16k | pp2048 | 1065 ± 9 | 1145 ± 3 | 1238 ± 2 | 1276 ± 1 |
| 16k | tg512 | 52.4 ± 7.7 | 78.7 ± 6.7 | 106.4 ± 1.3 | 109.3 ± 4.3 |

16k c8: 109.3 tok/s (v3b 22.1, v3a 19.7). The 14 GiB pool holds all 8 requests, so none wait for KV space.
Tokens per step 3.2–3.4 (accept/draft 0.54–0.60).

**High-acceptance**: counting (T=0, thinking off, 5 rounds per level, every round saved) and copy-heavy (3 rounds per
task count, low effort).

| workload | c1 | c2 | c4 | c8 | tokens/step |
|---|---|---|---|---|---|
| counting, max of 5 rounds | 76.9 | 142.4 | 243.8 | 360.1 | 4.86–5.00 per round |
| counting, median of 5 rounds | 76.4 | 135.1 | 232.5 | 357.8 | |
| copy-heavy, max of 3 rounds | 74.7 | 123.4 | 183.8 | 265.3 | 4.93–4.95 |

Copy-heavy at 3/5/6/7 tasks: 147.9 / 220.1 / 223.0 / 244.3.

**KV capacity**: per 3,024 tokens of context a request takes one KV page in each of 13 attention groups, plus 37 GDN
state pages with compact records (185 without). Method and serve-log token counts:
[`kv-capacity.txt`](../results/tp1-v3c-20261005/kv-capacity.txt).

| context + 512 out | v3b (6 GiB, 1,958 pages) | v3c (14 GiB, 4,568 pages) |
|---|---|---|
| 16K | 7.4 requests | 39.7 |
| 64K | 4.2 | 14.1 |
| 128K | 2.6 | 7.5 |

`max_num_seqs` is 8. A 16 GiB pool (5,221 pages, 8.6 requests at 128K) was screened on the other Spark and ended
INCONCLUSIVE: 16K c4 -2.0% (noise 1.5%), lowest MemAvailable 12.6 GiB
([report](../results/tp1-v3c-20261005/screen-v3c-kv16-vs-v3b.txt)).

**Screen vs v3b** (one Spark, boots in the order v3b, v3c, v3c, v3b, T=0 probes; noise is the cell's own band).
Report: [`screen-v3c-kv14-vs-v3b.txt`](../results/tp1-v3c-20261005/screen-v3c-kv14-vs-v3b.txt).

| cell | change | noise |
|---|---|---|
| fresh c1 | +0.8% | 6.5% |
| fresh c4 | +2.5% (CI +0.9, +4.1) | 1.6% |
| fresh c8 | -0.5% | 1.9% |
| 16K c4 | +2.4% | 3.6% |
| counting c8 | +3.1% (CI +2.3, +4.1) | 1.0% |
| 16K c8, wall time per run | 347 / 370 s -> 125 / 126 s | |
| pp2048 c1 | +0.7% | 3.3% |
| tg512 c1 / c8 | -0.3% / +2.2% | 9.8% / 7.8% |

Acceptance per draft position: v3b 0.818 / 0.667 / 0.545 / 0.447, v3c 0.818 / 0.667 / 0.542 / 0.446. T=0 output
identity check passed. Logprobs vs v3b: mean |Δ| 0.033–0.036, self-noise 0.036–0.041.

**Quality gate**: hardmode 93/100 (v3b 91; run-to-run band 86-93), TC-45 100/100, fidelity 20/20 at
8k/32k/64k/128k plus 128k seeds 11 and 13 at 20/20, batch stragglers c8/c12/c16 with 0 preemptions (3.98-3.99 accepted
per 4 drafts), min MemAvailable 15.62 GiB (dgx-01) / 15.01 GiB (dgx-02). Files: `gate-*` in the results directory.

## Single Spark v3b (2026-10-04)

Release 1× v1.2.0 (old name v3b), history.

Recipe `qwen3.8-flash-next-1x-dgx-spark` (one GB10, TP=1), image
`ghcr.io/ursuciprian/spark-vllm-b12x:tp1-v3b-20261004-5bf24021-0632e506-warm`
(digest `sha256:7308411dca81d1454cfc84725f87c9db80a6963ad7d4568a0255a046d51b90fa`), checkpoint revision `7c4f1bc1`.
v3b = v3a + `VLLM_PLE_MMAP_PREFILL_WILLNEED=1`: prefill-sized PLE table gathers get read-ahead before the copy, so
rows that left the page cache are no longer read back one page fault at a time. Decode is unchanged.
Raw files: [`results/tp1-v3b-20261004/`](../results/tp1-v3b-20261004/).

**Coding**: llama-benchy `--prompt-mode task`, 2048 new prompt tokens, up to 512 out, thinking on, temperature 1.0 /
top-p 0.95 / top-k 20, prefix caching, 3 runs, one boot. Total tok/s, mean ± sd over runs.

| depth | test | c1 | c2 | c4 | c8 |
|---|---|---|---|---|---|
| 0 | pp2048 | 1767 ± 29 | 2037 ± 14 | 2063 ± 21 | 2156 ± 45 |
| 0 | tg512 | 55.0 ± 3.1 | 76.5 ± 9.1 | 99.8 ± 2.9 | 130.2 ± 9.1 |
| 16k | ctx_pp (fill) | 2103 ± 40 | 2153 ± 14 | 2198 ± 0 | 1984 ± 42 |
| 16k | pp2048 | 1045 ± 15 | 1130 ± 9 | 1219 ± 1 | 119 ± 4 |
| 16k | tg512 | 54.6 ± 4.2 | 76.3 ± 8.7 | 99.0 ± 1.9 | 22.1 ± 2.0 |

16k c8: the 6 GiB KV pool fills and requests are deferred (same in v3a).

**A/B vs v3a settings** (same image, knob off vs on; 6 fresh boots per arm over 2 Sparks in ABBA order, llama-benchy
T=0, 3 runs per cell). Total tok/s, mean over boots; noise is the pooled run-to-run spread.
Report: [`ab-report-v3b-vs-v3a.txt`](../results/tp1-v3b-20261004/ab-report-v3b-vs-v3a.txt).

| cell | v3a | v3b | change | noise |
|---|---|---|---|---|
| pp2048 c1 | 1163.7 | 1747.7 | +50.2% | 2.3% |
| pp2048 c4 | 1724.8 | 2058.4 | +19.3% | 1.7% |
| pp2048 c8 | 1963.1 | 2144.8 | +9.3% | 2.4% |
| 16k fill c1 | 2000.8 | 2093.0 | +4.6% | 1.5% |
| 16k fill c2-c8 | | | -0.0 to +1.8% | 1.5-1.9% |
| tg512 c1-c8, depth 0 and 16k | | | -3.1 to +1.9% | 2.5-14% |

pp2048 c1 within-node sd over boots fell from 32.0 to 14.9 tok/s. The prefill-sized gathers in that cell took 33-34 s in
total per run before and 17-18 s after.

**Quality gate**: hardmode 91/100 (v3a 92; run-to-run band 86-93), TC-45 100/100, fidelity 20/20 at
8k/32k/64k/128k plus 128k seeds 11 and 13 at 20/20, batch stragglers c8-c16 with 0 preemptions (3.98-3.99 accepted per
draft), min MemAvailable 14.01 GiB.

## Single Spark v3a (2026-10-04)

Release 1× v1.1.0 (old name v3a), history.

Recipe `qwen3.8-flash-next-1x-dgx-spark` (one GB10, TP=1), image
`ghcr.io/ursuciprian/spark-vllm-b12x:tp1-v3a-20261004-5bf24021-7fa812b3-warm`, checkpoint revision `7c4f1bc1`.
v3a = v2 + `VLLM_PLE_MMAP_KEEPALIVE_MS=50` (keeps the NVMe drive out of its power-saving state between decode steps).
Raw files: [`results/tp1-v3a-20261004/`](../results/tp1-v3a-20261004/).

**Coding**: llama-benchy `--prompt-mode task`, 2048 new prompt tokens, up to 512 out, thinking on, temperature 1.0 /
top-p 0.95 / top-k 20, prefix caching, 3 runs, one boot. Total tok/s, mean ± sd over runs.

| depth | test | c1 | c2 | c4 | c8 |
|---|---|---|---|---|---|
| 0 | pp2048 | 1201 ± 20 | 1583 ± 155 | 1666 ± 96 | 1947 ± 59 |
| 0 | tg512 | 50.0 ± 1.3 | 73.3 ± 7.8 | 103.7 ± 2.4 | 117.6 ± 4.8 |
| 16k | pp2048 | 1010 ± 40 | 1116 ± 30 | 1231 ± 3 | 99 ± 20 |
| 16k | tg512 | 51.2 ± 4.8 | 77.6 ± 10.9 | 102.5 ± 3.4 | 19.7 ± 2.6 |

16k c8: the 6 GiB KV pool fills and requests are deferred (same in v2); a fix is in progress.

**Paired A/B vs v2** (ABBA, 4 passes over 2 Sparks, temperature 0, same prompts per pair).
Change in % with 95% CI; negative step time is faster.

| cell | n | step time | tok/s |
|---|---|---|---|
| fresh c1 | 32 | -0.7 [-1.0, -0.5] | +2.3 [+0.0, +4.1] |
| fresh c2 | 32 | -0.6 [-1.0, -0.1] | +1.5 [-0.6, +3.5] |
| fresh c4 | 48 | -8.4 [-8.8, -8.0] | +7.6 [+5.8, +9.4] |
| fresh c8 | 32 | -5.1 [-5.6, -4.7] | +4.9 [+3.1, +6.8] |
| 16k c1 | 32 | -0.9 [-1.3, -0.5] | +2.3 [+0.2, +4.4] |
| 16k c2 | 32 | -0.6 [-1.1, -0.1] | +2.8 [+1.2, +4.4] |
| 16k c4 | 48 | -8.0 [-8.5, -7.4] | +7.7 [+5.9, +9.4] |
| counting c1-c4 | 32-48 | -0.6 to +0.1, within CI | +0.0 to +0.6, within CI |
| counting c8 | 32 | -3.1 [-3.5, -2.8] | +3.6 [+3.0, +4.2] |

16k c8 (n=12) is not measurable in either arm (KV pool churn). MTP acceptance per draft position is unchanged in every
cell (e.g. fresh c4 0.80/0.63/0.49/0.39 in both).

**Quality gate**: hardmode 92/100, TC-45 100/100, fidelity 20/20 at 8k/32k/64k/128k plus 128k seeds 11 and 13 at 20/20,
batch stragglers c8-c16 with 0 preemptions (3.98-3.99 accepted per draft), min MemAvailable 13.97 GiB.

## llm-inference-bench, 2× b1.4 and 1× v3b / v3c (2026-10-05)

llm-inference-bench 0.7.6: decode 30 s per cell at c1/c4/c8 with 0 / 16K / 64K tokens of context in each prompt,
standalone cold prefill 8K-128K, hotel-lights (8 runs at c8), server default sampling. One boot per setup. Aggregate
decode tok/s, with tokens per step from the server's spec-decode counters.

| setup | ctx | c1 | c4 | c8 |
|---|---|---|---|---|
| 2× b1.4 | 0 | 64.8 (2.69) | 171.2 (2.79) | 248.6 (2.82) |
| 2× b1.4 | 16K | 73.3 (2.86) | 175.0 (2.92) | 254.9 (2.97) |
| 2× b1.4 | 64K | 77.8 (3.08) | 165.4 (2.85) | 257.4 (3.01) |
| 1× v3c | 0 | 43.7 (2.67) | 106.2 (2.87) | 165.7 (3.12) |
| 1× v3c | 16K | 43.0 (2.66) | 116.9 (3.16) | 165.6 (3.28) |
| 1× v3c | 64K | 43.3 (2.68) | 113.9 (3.12) | 160.4 (3.18) |
| 1× v3b | 0 | 46.9 (2.86) | 116.5 (3.08) | 168.4 (3.18) |
| 1× v3b | 16K | 45.3 (2.78) | 112.0 (3.07) | 174.8 (3.30) |
| 1× v3b | 64K | 44.3 (2.76) | 106.3 (2.94) | not run: 8 × 64K does not fit 379,362 tokens |

Tokens per step follow the sampled text and differ between runs; decode tok/s divided by tokens per step is within
3% between v3b and v3c in every c1 and c4 cell.

| standalone prefill, tok/s | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|
| 2× b1.4 | 2,857 | 2,931 | 2,829 | 2,664 | 2,384 |
| 1× v3b | 2,162 | 2,207 | 2,169 | 2,087 | 1,901 |
| 1× v3c | 2,157 | 2,209 | 2,174 | 2,085 | 1,899 |

hotel-lights x8: 2× b1.4 8/8, 1× v3b 7/8, 1× v3c 5/8. Of the three v3c misses, two gave no final number the scorer
could read and one gave 49 (expected 48); with 8 runs the difference from v3b is not significant (Fisher exact
p = 0.57). A 32-run rerun per recipe ([#87](https://github.com/ursuciprian/qwen3.8-flash-next-dgx-spark-tp-2/issues/87))
gave v3c 21/32 and v3b 23/32 (Fisher exact p = 0.79), with every run ending on its own stop token
([`results/hotel-ab-20261005/runs.jsonl`](../results/hotel-ab-20261005/runs.jsonl)).

Counting sweep in the same run (5 rounds per level, every round saved), max / median of 5 rounds:

| setup | c1 | c2 | c4 | c8 | c16 |
|---|---|---|---|---|---|
| 2× b1.4 | 122.4 / 119.5 | 221.7 / 211.1 | 389.8 / 350.0 | 558.0 / 544.1 | 795.3 / 787.3 |
| 1× v3b | 77.1 / 76.4 | 138.9 / 133.7 | 243.6 / 220.5 | 348.7 / 344.9 | |
| 1× v3c | 76.9 / 76.4 | 142.4 / 135.1 | 243.8 / 232.5 | 360.1 / 357.8 | |

Raw files: [`results/lib-bench-20261005/`](../results/lib-bench-20261005/) and
[`results/tp1-v3c-20261005/bench/`](../results/tp1-v3c-20261005/bench/).

## Copy-heavy and counting refresh (2026-10-04)

2× Spark b1.4 (`b1.4-20261001-b7fbaf96-a7e649d8-warm`) and 1× Spark v3a (`tp1-v3a-20261004-5bf24021-7fa812b3-warm`) on
both Sparks, one boot each. Raw files: [`results/showcase-20261004/`](../results/showcase-20261004/)
(`A/` 2×, `B/dgx01/` and `B/dgx02/` 1×).

**Copy-heavy benchmark**: 1–8 concurrent copy tasks from a shared cached prefix, low reasoning effort, 1,500 tokens out,
3 rounds per task count; tok/s over the window where all tasks decode. Max of 3 rounds / median of 3 rounds.

| build | 1 | 2 | 4 | 8 | tokens/step |
|---|---|---|---|---|---|
| 2× b1.4 | 117.2 / 116.4 | 187.1 / 187.0 | 290.1 / 285.9 | 439.4 / 436.8 | 4.91–4.95 |
| 1× v3a, dgx-01 | 73.9 / 73.4 | 114.8 / 114.5 | 181.2 / 174.8 | 270.8 / 262.9 | 4.91–4.97 |
| 1× v3a, dgx-02 | 74.9 / 74.4 | 117.0 / 115.0 | 192.8 / 184.6 | 263.1 / 260.8 | 4.91–4.97 |

**Counting** ("list the numbers from 1 to 300", temperature 0, thinking off, 5 rounds). Aggregate tok/s; each file
stores the median of its 5 rounds only.

| build | c1 | c2 | c4 | c8 | c16 | tokens/step |
|---|---|---|---|---|---|---|
| 2× b1.4 | 119.5 | 216.6 | 362.9 | 541.2 | 770.1 | 4.95–4.97 |
| 1× v3a, dgx-01 | 75.0 | 133.3 | 220.4 | 348.9 | | 4.94–4.97 |
| 1× v3a, dgx-02 | 76.5 | 138.7 | 219.6 | 353.1 | | 4.93–4.98 |

The 2× counting run is below the max 2026-10-01 b1.4 run in every cell (120.3 / 366.5 / 541.3 / 779.7 at c1/c4/c8/c16),
so the README keeps the 2026-10-01 values.

**Default-prompt llama-benchy, 1× v3a on dgx-02**: default book prompt, pp2048 / tg128, prefix caching, 3 runs, total
tok/s mean ± sd. Accepted per draft 0.50–0.61 (3.0–3.4 tokens/step).

| depth | pp2048 c1 | pp2048 c2 | pp2048 c5 | tg128 c1 | tg128 c2 | tg128 c5 |
|---|---|---|---|---|---|---|
| 0 | 1160 ± 59 | 1490 ± 65 | 2264 ± 4 | 53.6 ± 2.4 | 73.4 ± 5.6 | 107.8 ± 2.1 |
| 4k | 1072 ± 58 | 1191 ± 71 | 1409 ± 3 | 49.6 ± 6.0 | 81.9 ± 4.8 | 99.4 ± 1.2 |
| 8k | 950 ± 3 | 1007 ± 38 | 1054 ± 1 | 51.1 ± 1.8 | 77.5 ± 3.4 | 74.7 ± 3.7 |
| 16k | 1095 ± 9 | 1146 ± 31 | 1267 ± 1 | 47.6 ± 2.5 | 76.9 ± 6.9 | 104.9 ± 5.0 |
| 32k | 787 ± 4 | 841 ± 1 | 882 ± 1 | 50.3 ± 2.9 | 73.7 ± 3.7 | 70.3 ± 1.2 |
| 64k | 774 ± 6 | 826 ± 4 | 50 ± 4 | 55.5 ± 2.7 | 73.3 ± 1.4 | 3.2 ± 0.3 |
| 100k | 1209 ± 7 | 1297 ± 5 | not run | 53.1 ± 1.5 | 67.4 ± 9.0 | not run |

64k c5: decode drops to ~3 tok/s; five ~68k-token contexts take most of the ~379k-token KV pool, the same kind of limit
as 16k c8 in the coding grid. 100k c5 and every depth at c10 beyond 8k were skipped (KV size) or cut by the 90-minute cap; the c10
rows that ran (max_num_seqs 8, so 2 requests queue) are in `B/benchy/g4.md.live.md`. This run predates v3b, whose
prefill read-ahead raises pp2048 c1.

## Coding probe, 36 prompts in four languages (2026-10-06)

Single-request decode speed on short coding requests: 12 Python and 8 each C++, Rust and Go (write a function, fix a
bug, refactor, write tests). One request at a time, up to 768 tokens out, each prompt sent once per setting:

- T=0, thinking off: temperature 0, `enable_thinking=false`.
- Server defaults: only model, messages and `max_tokens`, so the recipe's sampling and its `medium` thinking default
  apply. 34 of 36 requests (2×) and 33 of 36 (1×) stopped at 768 tokens, and about two thirds of the streamed chunks
  were reasoning, so these rows measure thinking plus the start of the answer.

Decode tok/s = (completion tokens − 1) / (time of last token − time of first token). Tokens/step comes from the
`vllm:spec_decode_*` counters around each request. Setups: 2× Spark b1.4 (the shipped recipe, dgx-01 + dgx-02) and
1× Spark v3d (the shipped recipe and published image `tp1-v3d-hf-20261005-21e0b201-5dad364d-warm`, alone on dgx-02).
Raw files and the probe script: [`results/coding-probe-k55-20261006/`](../results/coding-probe-k55-20261006/).

Decode tok/s, median of the prompts (max in brackets):

| Prompts | 2× b1.4, T=0, thinking off | 1× v3d, T=0, thinking off | 2× b1.4, server defaults | 1× v3d, server defaults |
|---|:---:|:---:|:---:|:---:|
| 12 Python | 103.1 (109.9) | 73.2 (77.0) | 87.7 (97.2) | 60.0 (65.8) |
| 8 C++ | 113.5 (120.6) | 75.6 (81.8) | 88.3 (93.8) | 62.1 (67.2) |
| 8 Rust | 108.5 (115.7) | 76.3 (79.7) | 86.3 (90.7) | 58.1 (66.3) |
| 8 Go | 104.8 (115.5) | 71.6 (77.4) | 85.3 (93.2) | 59.1 (64.2) |
| All 36 | 106.2 (120.6) | 72.9 (81.8) | 87.5 (97.2) | 59.7 (67.2) |
| Tokens/step, all 36 | 4.01 | 3.96 | 3.44 | 3.38 |
| TTFT median, all 36 | 129 ms | 206 ms | 131 ms | 199 ms |

Each cell is one pass over its prompts on one boot. An earlier 1× v3d boot that ran only the 12 Python prompts gave
71.0 (T=0, thinking off) and 62.3 (server defaults), against 73.2 and 60.0 above.

## High concurrency, max_num_seqs 32 (2026-10-05)

Measured with `max_num_seqs` 32 and CUDA graphs up to 160 rows. The shipped recipes use 16 (2×) and 8 (1×), and the
quality gate was not run at this cap. One fresh boot per setup: 2× Spark b1.4 (image `b1.4-20261001-b7fbaf96-a7e649d8-warm`,
KV 3,615,479 tokens) and 1× Spark v3d (image `tp1-v3d-20261005-21e0b201-5dad364d-warm`, checkpoint files at a local
path, KV 993,754 tokens). Raw files: [`results/high-conc-k46b-20261005/`](../results/high-conc-k46b-20261005/)
([`summary.md`](../results/high-conc-k46b-20261005/summary.md) has every cell, including medians, TTFT and per-request speed).

**Counting** (T=0, thinking off, 320 tokens out, 5 rounds per level), aggregate tok/s, max of 5 rounds:

| setup | c1 | c8 | c16 | c32 |
|---|---|---|---|---|
| 2× b1.4 | 121.9 | 552.4 | 781.9 | 994.4 |
| 1× v3d | 84.6 | 366.2 | 522.2 | 675.9 |

**Copy-heavy** (low effort, 1,500 tokens out, 3 rounds per stream count), window tok/s, max of 3 rounds:

| setup | 1 | 8 | 16 | 32 |
|---|---|---|---|---|
| 2× b1.4 | 116.7 | 439.4 | 644.9 | 910.7 |
| 1× v3d | 80.3 | 282.6 | 405.2 | 565.2 |

Tokens per step 4.91–5.00 in both workloads.

**Coding** (llama-benchy task mode, pp2048 tg512, depth 0, T=1.0, 3 runs), tg tok/s total, max of 3 runs:

| setup | c16 | c32 | tokens/step |
|---|---|---|---|
| 2× b1.4 | 232.0 | 290.7 | 3.28 / 3.32 |
| 1× v3d | 152.1 | 198.7 | 3.28 / 3.37 |

**Straggler probe** at c8/c16/c32: 0 preemptions on both setups (3.98–3.99 accepted per 4 drafts); c32 round wall
10.0 s (2×) and 15.1 s (1×) for 320 tokens per request.

**Memory**: lowest MemAvailable 5.19 GiB (dgx-01) / 6.58 GiB (dgx-02) on 2×, 4.46 GiB on 1×. A 1× boot at
`max_num_seqs` 16 on the other Spark was stopped by the 4 GiB MemAvailable guard during startup.

