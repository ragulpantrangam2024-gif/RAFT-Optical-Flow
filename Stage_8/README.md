# Stage 8 – RAFT CPU Performance Optimization

## Overview

This stage evaluates pretrained RAFT Large (`C_T_SKHT_V2`) on CPU using the MPI-Sintel dataset. The experiments investigate inference speed, accuracy, memory consumption, resolution and temporal consistency.

**Hardware:** Intel Core i5-7200U (2 cores / 4 threads)  
**Framework:** PyTorch 2.15.0+cpu, Torchvision 0.29.2+cpu

## Tasks

### Task 1 – CPU Performance Optimization
Compared CPU threads, inference modes and input resolutions.

- Four CPU threads provided the fastest tested configuration.
- 50% resolution reduced runtime by approximately 74.6%.

### Task 2 – Recurrent Iteration Analysis
Evaluated RAFT with 1, 2, 4, 6, 8 and 12 updates.

- 2 updates provided the fastest inference.
- 12 updates achieved the lowest EPE (0.121856 px).
- 8 updates offered a useful speed–accuracy compromise.

### Task 3 – Multi-Sequence Resolution Benchmarking
Evaluated three resolutions across five Sintel sequences (10 image pairs).

| Resolution | Runtime | Weighted EPE |
|---|---:|---:|
| 100% | 9.99 s | 1.0775 |
| 75% | 5.45 s | 1.2634 |
| 50% | 2.64 s | 2.2976 |

75% resolution reduced runtime by 45.5% with a 17.3% increase in EPE.

### Task 4 – CPU Memory Profiling
Measured model loading and inference memory consumption.

- Model loading RSS increase: 38.50 MB.
- Additional peak RSS at 100%: 298.78 MB.
- Additional peak RSS at 75%: 117.15 MB.
- Additional peak RSS at 50%: 34.42 MB.

### Task 5 – Temporal Consistency Analysis
Evaluated 25 consecutive frame pairs across five Sintel sequences.

- Mean per-pair EPE: 3.2406 px.
- Mean temporal change EPE: 4.5575 px.
- `ambush_4` showed the highest prediction errors.
- `alley_1` demonstrated the most stable performance.

### Task 6 – Final Performance Analysis
Consolidated results from Tasks 1–5 and developed CPU optimization recommendations.

- **Accuracy:** 100% resolution, 12 updates.
- **Balanced:** 75% resolution, 8 updates.
- **Speed:** 50% resolution, 2–4 updates.

*These combined configurations are recommendations from separate experiments, not jointly benchmarked settings.*

## Technologies

Python, PyTorch, Torchvision, OpenCV, NumPy, Matplotlib, psutil and MPI-Sintel.

## Conclusion

Stage 8 demonstrates how input resolution, recurrent updates and CPU resources influence RAFT performance. Reducing resolution provides the strongest measured improvement in runtime and memory consumption, while recurrent refinement improves accuracy at additional computational cost.

*Experiments use selected Sintel training sequences and are not official benchmark test results.*