# One-warp CUDA control for WBC projection

This second GPU implementation tests the sensitivity of the original measurement to the projection routine. It keeps the original CPU implementation and uses the same three whole-body control (WBC) inputs. The original GPU kernel assigns its working-set and QR step to a single thread. The new kernel uses one 32-thread CUDA block per request, so a batch launches one warp for each of its independent right-hand sides. All measured commands, copies, timing boundaries, sleeps, seed handling and synchronization come from [the original driver](../cuda/wbc.cu).

## Reproduce

Use the Linux environment for the original study. Set CUDA_HOME, CUDAHOSTCXX and GPU_ARCH exactly as in the baseline. The setup also needs the same robot model and drivers as the baseline. Run from the repository root. BASE denotes the accepted baseline data directory containing design.json, receipt.json and the raw and NPZ files for all three inputs.

~~~bash
set -eu
export BASE=/path/to/accepted/baseline/data
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
python -B -m unittest revision.warp.test_warp -v
python -B -m revision.warp.check "$BASE"
work=$(mktemp -d)
bash revision/warp/build.sh "$work/build"
export RICO_CUDA="$work/build/bin/wbc_gpu"
python -B -m revision.guard --gpu --cpu 4 "$work/trial" python -B -m revision.warp
data="$work/trial/$(cat "$work/trial/accepted.txt")/data"
python -B -m revision.warp.audit "$data" --baseline "$BASE" --out "$work/warp.json"
~~~

Core 4 is an example. Select the same isolated performance core as for the baseline on the target laptop. The guard checks quiet time, the sibling core, power, thermals and other GPU processes. Preserve rejected attempts and collect a fresh run if needed. The build directory, trial root and summary filename must be new. Keep the generated source, variant.json, compiler information, executable hash and accepted trial with its guard logs.

The generator checks four original source hashes before use. It replaces the GPU kernel in memory, changes both GPU launch widths from 64 to 32 and writes a separate translation unit. The host solver and the remainder of the driver are copied verbatim. The build script and Python recording script are byte copies of the original files. The launcher checks the generated files and executable digest before running the copy. The original repository sources remain unchanged.

## Algorithm

The fixed positive diagonal metric and equality rows reduce each 30-variable WBC problem to a 12-dimensional Euclidean projection with 48 inequality rows. The same equality elimination, perturbations of the linear term, and packed matrices are used in both implementations. The full fixed-matrix reduction happens before recording. Each request still computes its unconstrained point and all 48 reduced bounds.

- The first 32 rows and the remaining 16 rows are processed in parallel. Warp-wide maximum reductions and ballots select the most negative active multiplier for deletion or the largest primal violation for insertion. The strict threshold is $10^{-9}$ in each direction. Ties choose the smallest eligible active slot or row index.
- A QR factorization of $B_W^\top$ uses two passes of modified Gram–Schmidt. Each selected row is distributed over 12 lanes with zeros through lane 15. Shuffle reductions implement each inner product. The independent vector entries are updated in parallel. The order of successive Gram–Schmidt columns remains sequential.
- The active row indices, coordinates and multipliers are distributed by slot. Appending a row keeps the existing prefix of the factorization. Deleting a row keeps only the prefix before that slot, recomputes the remaining columns and reconstructs the projection. This reuse is confined to one solve. No active rows, pivots or iteration counts are prescribed. A new request begins with an empty working set.
- In $B_W^\top=QR$, the new coordinate is obtained from $R^\top c=d_W$ using a parallel inner product. The projected vector is $Qc$. Back substitution for $R\lambda=-c$ applies each solved component to all preceding rows at once. Failure codes retain the original meanings, with an 80-round cap, a $10^{-12}$ rank test and a full-set guard.

A different summation order and prefix reuse can change floating-point rounding or pivot choices near a tie. The source also changes block size, caches scanned rows, and skips unnecessary primal scans on dual removals. A comparison with the original GPU implementation therefore measures the combined implementation changes. The unchanged CPU implementation refactors each working set from scratch. It is a control for this particular dense projection. The kernel supplies no general solver, convergence proof, infeasibility certificate or worst-case time guarantee.

## Measurement and audit

The two single-request GPU modes respectively retain and reload the reduction matrices. Both upload the current vector, download the answer, and synchronize the stream. Empty launches and the two transfer-only controls are unchanged. The default run contains 50 warmups and 10,000 measured calls per method and case. Each batch uses distinct requests with shared reduction matrices. For sizes 1, 8, 64 and 512, the original driver alternates the GPU and serial CPU arms in seeded random order, with five warmups and 100 measured repeats. Total synchronized batch wall time divided by batch size is a throughput measure. A control deadline must be assessed using single-request observations under the intended pipeline.

The host-only arithmetic model independently chooses pivots for each saved request and reuses common factorizations in Python only to expedite checking. It emulates the reduction tree, QR suffix handling and dual updates against the original recorded CPU answers. It cannot check device execution or generate timing evidence.

The variant audit runs the [original numerical audit](../cuda/audit.py) on the new record. Each candidate is checked in original coordinates, including primal equality and inequality errors, stationarity, dual sign and complementarity. The original success rule requires a zero code and maximum absolute residual at most $10^{-6}$. Batch answers must also agree with the corresponding single method within $10^{-7}$ in maximum component error. Single-call and batch summaries exclude warmups. The paired diagnostic includes warmups, requires identical input bytes, method order, indexed batch windows, device description and build settings, and separately counts output, iteration and status differences. Omit the baseline argument for the standalone audit if only the second recording is available.

Record the two implementations in separate guarded runs. Compare each GPU implementation against its own interleaved CPU control. Host timings, device clocks, transfer cost and launch overhead can vary across runs. These tests cover three fixed WBC matrices and one family of right-hand-side changes. They do not measure general GPU performance, closed-loop control or end-to-end controller latency.
