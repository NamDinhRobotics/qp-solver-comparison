# Native CUDA timing for one command and batches

The [driver](wbc.cu) implements a reduced-space working-set projection in double precision on a CPU and GPU. It addresses the specific 30-variable whole-body QPs here, with 18 independent equality constraints, 48 inequality rows and a positive diagonal cost. It is a controlled comparison of two implementations of one algorithm on one laptop. Fixed preprocessing, memory allocation and robot-model evaluation are excluded.

## Timed work

1. [Input preparation](__main__.py) solves the equality part once and stores 12 free directions scaled by the cost metric. For each input it perturbs only the first three linear terms. Amplitudes are 0.001 times the larger of 1 and the absolute linear term. Angular frequencies are 0.013, 0.017 and 0.019 radians per input index.
2. A CPU core or a dedicated GPU block solves each request from an empty working set. The original 64-thread version has serial QR updates. The [32-thread variant](../warp/README.md) uses cooperative reductions, caching and QR reuse within a request. Both executables keep the same CPU implementation. This comparison changes several operations together.
3. Six single-command paths are shuffled each round, with 50 warm-ups then 10,000 measured requests per path and input. The CPU call uses host arrays. Resident GPU service uploads 240 bytes, solves and returns 248 bytes including status and iterations. Reload also uploads 26,832 bytes of reduced data. The remaining three controls measure an empty synchronized launch, a symmetric 23,808-byte copy each way and a 23,808-byte upload with a 240-byte return. GPU intervals end after stream synchronization. Transfer controls and solver paths differ in payload, overlap and call pattern. Subtracting their medians does not identify a kernel cost.
4. Batch comparisons use serial CPU and resident GPU paths, shuffled within a pair. Each batch size 1, 8, 64 and 512 has five warm-up pairs and 100 measured pairs. Requests inside a batch use different right-hand sides. Subsequent batches may revisit the same inputs. A throughput comparison assumes concurrent availability and omits the wait for accumulating a batch.

## Reproduce

Follow [the build guide](../BUILD_NATIVE.md). From the repository root, keep the pinned Go2 model, both binary paths and single-thread environment. The recording command creates new folders only.

~~~bash
data="$work/gpu-recordings"
python -B -m revision.collect --data "$data" --only cuda warp --execute
python -B -m revision.gpu_orders --data "$data" --out "$work/gpu-audit"
~~~

The first pair is the primary comparison. Three additional pairs test repeatability after differing host medians were observed. The sequence, excluding intervening studies, is block–warp, warp–block, block–warp, warp–block. Each member requires a fresh quiet interval. No pair is selected for speed. The programs use the same problem order and random seeds, so repetitions indicate within-machine variation at fixed inputs. Hardware clocks may vary under the recorded power policy.

The [offline audit](audit.py) recovers active multipliers by least squares with a slack cutoff of 1e-7 and checks five unscaled KKT residuals (threshold 1e-6). For batches it also compares the primal with the corresponding single solve on the same path (1e-7 maximum component distance). [Paired checks](../warp/audit.py) compare order, bytes, device information, statuses, rounds and solutions. [The combined audit](../gpu_orders.py) checks build identity, case counts, all paired records and the 1 ms count for each path. It writes block-level summaries and `orders.csv` in microseconds. The batch ratio is median **CPU divided by GPU**. It has no connection to the sparse/condensed ratio elsewhere in the study.
