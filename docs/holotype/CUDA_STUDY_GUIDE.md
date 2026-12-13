# CUDA study guide: from C++ to the RTX 5090

Owner: Juan Manuel Ramallo · Agent: Cartographer · Started: 2026-12-13
Target machine: RTX 5090 (GB202, Blackwell, compute capability 12.0), Ryzen 9 9950X3D, Linux.

## 1. Bibliography

| Source | What it gives | Link |
|---|---|---|
| *Programming Massively Parallel Processors: A Hands-on Approach*, 4th ed. (2022), Wen-mei W. Hwu, David B. Kirk, Izzat El Hajj | The standard textbook: concepts, parallel patterns, exercises | Elsevier / Morgan Kaufmann |
| CUDA C++ Programming Guide (toolkit 13.x) | Language, memory model, limits per compute capability | https://docs.nvidia.com/cuda/cuda-programming-guide/ |
| Blackwell Tuning Guide | What changes on compute capability 12.0 | https://docs.nvidia.com/cuda/blackwell-tuning-guide |
| CUDA C++ Best Practices Guide | Optimisation priorities, the APOD cycle | https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ |
| Nsight Compute documentation | Meaning of every profiler metric | https://docs.nvidia.com/nsight-compute/ |
| NVIDIA RTX Blackwell architecture whitepaper | Chip layout, SM design, memory system | https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf |

The book predates Blackwell, so its hardware numbers are examples from older GPUs. Its reasoning still holds; take the limits from the Programming Guide.

## 2. Map of the book (4th edition), by study angle

Chapter titles are paraphrased; check them against your copy.

| Part | Chapters | Angle | What to get out of it |
|---|---|---|---|
| Fundamentals | 1 Introduction | E | Why throughput hardware differs from latency hardware |
| | 2 Heterogeneous data parallel computing | A, C | First kernel, host and device memory, `cudaMalloc`, `cudaMemcpy`, launch syntax |
| | 3 Multidimensional grids and data | A | Mapping 2D/3D data to thread indices |
| | 4 Compute architecture and scheduling | A, F | SMs, warps, SIMT, divergence, latency hiding, occupancy |
| | 5 Memory architecture and data locality | B | Memory spaces, tiling with shared memory, the matrix multiply example |
| | 6 Performance considerations | B, E | Coalescing, thread coarsening, a checklist of optimisations |
| Parallel patterns | 7 Convolution | D, B | Constant memory, tiling with halo cells |
| | 8 Stencil | D | 3D grids, register tiling |
| | 9 Parallel histogram | D | Atomics, privatisation |
| | 10 Reduction | D, A | Tree reduction, minimising divergence, warp shuffles |
| | 11 Prefix sum (scan) | D | Work efficiency, hierarchical scan |
| | 12 Merge | D | Dynamic input partitioning |
| Advanced patterns | 13 Sorting | D | Radix and merge sort on the GPU |
| | 14 Sparse matrix computation | D, B | Storage formats (COO, CSR, ELL) and their memory behaviour |
| | 15 Graph traversal | D | Frontier-based BFS, irregular work |
| | 16 Deep learning | D, F | Convolutional layers as matrix multiplies |
| | 17 to 18 Application case studies | E | Iterative reconstruction, electrostatic maps |
| | 19 Parallel programming and computational thinking | E, G | How to decompose a new problem |
| Advanced practices | 20 Heterogeneous computing cluster | E | MPI with CUDA (relevant to the four-machine cluster) |
| | 21 Dynamic parallelism | A | Kernels launching kernels |
| | 22 to 23 Advanced practices, outlook | F | Unified memory, streams, where hardware is going |

## 3. Key values for the RTX 5090 (compute capability 12.0)

| Value | Number | Source |
|---|---|---|
| Streaming multiprocessors (SMs) | 170 | Whitepaper |
| GPCs | 11 | Whitepaper |
| CUDA cores | 21,760 (128 per SM, 4 quarters of 32) | Whitepaper |
| Tensor cores | 680, 5th generation | Whitepaper |
| Boost clock | about 2.41 GHz | Board spec |
| Peak FP32 | about 105 TFLOPS (21,760 × 2 × 2.41 GHz) | Derived |
| L2 cache | 96 MB | Whitepaper |
| VRAM | 32 GB GDDR7, 512-bit, about 1,792 GB/s | Whitepaper |
| Roofline ridge point | about 58 FLOP per byte (105 TFLOPS ÷ 1.79 TB/s) | Derived |
| Warp size | 32 threads | Programming Guide |
| Max threads per block | 1,024 | Programming Guide |
| Max block dimensions | x, y up to 1,024; z up to 64 | Programming Guide |
| Max grid dimensions | x up to 2³¹−1; y, z up to 65,535 | Programming Guide |
| Max resident warps per SM | 48 (1,536 threads) | Blackwell Tuning Guide |
| Max resident blocks per SM | 32 | Blackwell Tuning Guide |
| 32-bit registers per SM | 65,536 (256 KB) | Programming Guide |
| Max registers per thread | 255 | Programming Guide |
| Unified L1 + shared memory per SM | 128 KB | Programming Guide, Tuning Guide |
| Max shared memory per SM (as shared) | 100 KB | Programming Guide |
| Max shared memory per block | 48 KB static; up to 99 KB with dynamic opt-in | Programming Guide |
| Shared memory banks | 32, 4 bytes wide | Programming Guide |
| Constant memory | 64 KB | Programming Guide |
| PCIe 5.0 x16 | about 64 GB/s each direction (x8 if a NIC shares the CPU lanes) | PCIe spec, MSI manual |
| Approximate latencies | register 1 clock; shared/L1 about 30; L2 about 300; VRAM about 600; host RAM over PCIe several microseconds | Microbenchmarks, UNVERIFIED on this card |

Measure the latency row yourself in exercise 6 and replace it.

## 4. Core concepts, one card each

### 4.1 Grid, block, thread (A)
**Remember:** you write code for one thread; the launch decides how many copies run.
A kernel launch `kernel<<<grid, block>>>(args)` creates a grid of blocks, each block a group of up to 1,024 threads. Each thread finds its data with `blockIdx`, `blockDim` and `threadIdx`. Blocks are independent and can run in any order, which is what lets the same code scale from a small GPU to 170 SMs.

### 4.2 Warps and SIMT (A, F)
**Remember:** the hardware moves threads 32 at a time.
Each block is cut into warps of 32 consecutive threads. A warp scheduler issues one instruction for a whole warp. If threads in a warp take different branches, the paths run one after another with the other lanes idle (divergence). Divergence between different warps costs nothing.

### 4.3 Latency hiding and occupancy (A, E)
**Remember:** the GPU hides waiting by switching to another ready warp, so it needs many warps resident.
Occupancy is resident warps divided by the maximum (48 on this card). It is limited by registers, shared memory, and block count. Worked example: 256 threads per block at 32 registers each uses 8,192 registers per block, so registers allow 8 blocks; threads allow 1,536 ÷ 256 = 6; result 6 blocks = 48 warps = 100%. At 64 registers per thread, registers allow only 4 blocks = 32 warps = 67%. (Real allocation rounds registers in chunks; use the Nsight Compute occupancy calculator for exact figures.) High occupancy helps only when the kernel is waiting on memory.

### 4.4 Memory spaces (B, C)
**Remember:** the closer the data, the cheaper; move data toward the cores once and reuse it.
Registers are private per thread. `__shared__` memory is shared by one block and lives in the SM. Global memory (`cudaMalloc`) is the 32 GB VRAM, cached in L2 and L1. `__constant__` memory is a 64 KB cached region that is fast when every thread in a warp reads the same address. Host memory is reached over PCIe and is the slowest of all.

### 4.5 Coalescing (B)
**Remember:** neighbouring threads should read neighbouring addresses.
When the 32 threads of a warp read consecutive 4-byte values, the hardware serves them with a few 32-byte sectors. Scattered or strided addresses multiply the traffic. Structure-of-arrays layouts usually coalesce better than arrays of structures.

### 4.6 Shared memory tiling and bank conflicts (B)
**Remember:** load a tile once from VRAM, reuse it many times from shared memory.
Tiling (the matrix multiply chapter) raises arithmetic intensity. Shared memory has 32 banks; when several threads of a warp hit different addresses in the same bank, the accesses serialise. Padding a 2D tile by one column is the classic fix.

### 4.7 Synchronisation and atomics (A, D)
**Remember:** `__syncthreads()` is a barrier for one block only; there is no cheap barrier across the whole grid.
Atomics (`atomicAdd` and friends) make concurrent updates safe but contend when many threads hit one address. Privatisation, giving each block its own copy and merging at the end, is the standard cure (histogram chapter).

### 4.8 Warp-level primitives (A, D)
**Remember:** threads in a warp can exchange registers directly.
`__shfl_down_sync`, `__ballot_sync`, `__any_sync` and `__all_sync` work inside a warp without shared memory. They make reductions fast and let a warp vote, which is how live branches can be counted and compacted.

### 4.9 Streams and transfers (B, E)
**Remember:** overlap copies with compute, and copy as little as possible across PCIe.
Pinned host memory (`cudaMallocHost`) enables asynchronous copies. Separate streams let transfers and kernels overlap. Unified memory simplifies code but still moves pages over the same bridge.

### 4.10 Roofline (E)
**Remember:** below about 58 FLOP per byte, the 5090 is limited by memory bandwidth, not by arithmetic.
Arithmetic intensity is FLOPs divided by bytes moved from VRAM. Most simple kernels sit far below the ridge, so the first optimisation is almost always reducing memory traffic, not adding maths.

## 5. The C/C++ layer

| Item | What to know |
|---|---|
| Function qualifiers | `__global__` (kernel, called from host), `__device__` (GPU only), `__host__ __device__` (both) |
| Memory qualifiers | `__shared__`, `__constant__`, `__managed__`; `__restrict__` tells the compiler pointers do not alias |
| Compile for this card | `nvcc -O3 -arch=sm_120 file.cu -o file`; add `-lineinfo` so Nsight maps metrics to source lines |
| Inspect what the compiler made | `cuobjdump -sass`, or the Source page in Nsight Compute; `--resource-usage` prints registers and shared memory per kernel |
| Error checking | Wrap every API call and check `cudaGetLastError()` after each launch |
| Device-side C++ | Templates, `constexpr`, classes without virtual dispatch across host/device, lambdas (`--extended-lambda` for device lambdas) |
| Libraries before hand-written code | CCCL: Thrust (algorithms), CUB (block and warp primitives), libcu++ (standard library pieces); cuRAND for random numbers |
| Randomness for simulations | cuRAND Philox per thread, seeded by thread index, gives independent streams with no shared state |

Minimal error check:

```cpp
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
```

## 6. Profiling with Nsight Compute

Run: `ncu --set full -o report ./program`, then open the report in the Nsight Compute GUI.

| Section or metric | What it tells you | City reading |
|---|---|---|
| GPU Speed Of Light | Percent of peak compute and memory used | Is the city short of workers or short of roads? |
| Roofline chart | Where the kernel sits against the ridge | Which limit you hit first |
| Achieved occupancy | Resident warps versus 48 | How many buses are on the streets |
| Warp state statistics | Why warps stall: long scoreboard (waiting on VRAM), barrier, math pipe busy | Where buses are stuck |
| Memory workload analysis | L1 and L2 hit rates, bytes moved per level | How often trips end at the market instead of the docks |
| Branch efficiency, divergent branches | How much of each warp is idle on branches | Empty seats per trip |
| Shared memory bank conflicts | Serialised shared accesses | Queues in the neighbourhood square |
| Source page | Metrics per line of C++ (needs `-lineinfo`) | Which street is jammed |

## 7. Study plan with exercises

Each exercise is a single `.cu` file, compiled for `sm_120`, profiled, and recorded with the card format from `CARTOGRAPHER_AGENT.md`.

| # | Status | Topic | Exercise | Prove with |
|---|---|---|---|---|
| 1 | TODO | First kernel (ch. 2) | Vector add; query `cudaGetDeviceProperties` and print every value in section 3 | Printed properties match the table |
| 2 | TODO | Indexing (ch. 3) | Grayscale a 4K image in 2D blocks | Correct output, Speed Of Light memory-bound |
| 3 | TODO | Warps and divergence (ch. 4) | Kernel with a branch on `threadIdx.x % 2` versus on `warp index % 2` | Branch efficiency drops only in the first |
| 4 | TODO | Occupancy (ch. 4) | Same kernel forced to 32, 64, 128 registers (`__launch_bounds__`, `-maxrregcount`) | Achieved occupancy and runtime per setting |
| 5 | TODO | Coalescing (ch. 6) | Read with stride 1, 2, 32 | Bytes per request and bandwidth fall with stride |
| 6 | TODO | Memory latency | Pointer-chasing kernel over arrays of 16 KB, 1 MB, 64 MB, 1 GB | Real clocks for L1, L2, VRAM on this card; replace the UNVERIFIED row |
| 7 | TODO | Tiling (ch. 5) | Naive versus tiled matrix multiply, then cuBLAS for reference | Arithmetic intensity and GFLOPS for each |
| 8 | TODO | Bank conflicts | Transpose with and without padding | Conflicts metric goes to zero |
| 9 | TODO | Reduction (ch. 10) | Tree reduction, then warp shuffle version, then CUB | Runtime and divergence per version |
| 10 | TODO | Histogram (ch. 9) | Global atomics versus privatised shared atomics | Atomic contention and runtime |
| 11 | TODO | Scan (ch. 11) | Block scan and CUB `DeviceScan` | Work efficiency, bandwidth |
| 12 | TODO | Streams | Copy, compute, copy in 4 streams with pinned memory | Overlap visible in Nsight Systems |
| 13 | TODO | Door loop, version 1 | Monty Hall: each thread runs N rounds with cuRAND Philox, counts stay and switch outcomes, warp shuffle reduction, one `atomicAdd` per block | Switch near 2/3, stay near 1/3; rounds per second; occupancy |
| 14 | TODO | Door loop, recurring | Each opened door leads to more doors; branches of different depth in one warp | Measure divergence; then sort or compact branches by depth with `__ballot_sync` and measure again |
| 15 | TODO | Door loop, comparison with reality | Copy only surviving branches to the CPU each step | PCIe bytes per step; show that pruning on the GPU cuts bridge traffic |

## 8. What each idea means for the door loop

- **One thread, one run of doors.** Keep the run's state (current door, opened door, bet, switch flag, counters) in registers. If it fits, the run never leaves its neighbourhood: this is constraint as leverage in hardware form.
- **Warps want branches that agree.** Runs that will take the same door should ride in the same warp. Grouping by depth or by the next decision keeps buses full.
- **Shared memory holds the revelations of a block.** Doors already opened for a group of branches can be kept once in the square instead of once per thread.
- **Pruning is compaction.** A warp vote counts live branches; compaction packs them so the next step runs on full warps.
- **The bridge is the real cost of comparing with reality.** Every comparison that can happen on the GPU should; send the CPU only the surviving branches and the summary.
- **Measure, then believe.** Each claim above becomes an exercise in section 7 with a number from the 5090.
