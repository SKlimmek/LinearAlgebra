# Linear Algebra Learning Project

This repository contains a personal project exploring performance-oriented implementations of basic linear algebra operations in C.

The goal of this project is to better understand how high-performance linear algebra libraries such as BLAS achieve good performance on modern CPUs.

The project focuses on understanding performance-relevant aspects such as:

- Column-major storage with leading dimensions (BLAS-style)
- Cache-friendly memory layouts
- Padded and aligned memory allocation
- OpenMP parallelization
- SIMD vectorization (AVX/FMA)
- Loop ordering

This project was developed primarily as a learning exercise and is not intended to replace existing linear algebra libraries.


## Build

Tested on:

- Windows 11
- GCC (MSYS2 UCRT64)
- OpenMP enabled

Build with:
- make

Example programs and benchmarks:

- make vectorExamples
- make matrixExamples
- make benchmark_dotProduct
- make benchmark_MatVec



## Project Structure
```
src/ Implementation files

include/ Header files

examples/ Example programs and benchmarks

Makefile Build configuration

README.md Project description
```

## Benchmarks

Benchmarks were performed on a desktop system with:

- Windows 11
- GCC (MSYS2 UCRT64)
- 20 logical CPU cores
- OpenMP enabled

### Dot Product
```
N = 20,000,000
reps = 30

Serial: 0.039 s
Parallel: 0.0159 s
Speedup: 2.45x
```
Dot product is strongly memory-bandwidth limited, therefore the speedup saturates well below the thread count.


### Matrix-Vector Multiplication

```
N = 2048
reps = 10

Serial: 0.0064 s
Parallel: 0.0023 s
Speedup: 2.78x

Serial: 1.31 GFLOP/s
Parallel: 3.65 GFLOP/s
```

The serial and parallel implementations use cache-friendly loop orders consistent with the chosen storage layout.

Matrix-vector multiplication is also largely memory-bandwidth limited, which limits achievable parallel speedup.

---

## Notes

This project was developed as a learning exercise to explore performance-oriented programming techniques.

The implementations aim to be clear and educational rather than feature-complete.

For production use, established libraries such as BLAS or Eigen should be preferred.