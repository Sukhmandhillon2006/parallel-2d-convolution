# Parallel 2D Convolution on HPC

A study of 2D discrete convolution in C, scaling from single-node OpenMP to multi-node hybrid MPI+OpenMP across UWA's **Kaya** cluster and Pawsey Supercomputing Centre's **Setonix**.

Built across CITS3402 *High Performance Computing* (Assignments 1 and 2) at The University of Western Australia.

📄 **See `Parallel_2D_Convolution_Report.pdf` for the full technical report**, including methodology, benchmarks, and analysis.

---

## Repository structure

```
parallel-2d-convolution/
├── README.md
├── Parallel_2D_Convolution_Report.pdf   # combined report (Assignments 1 & 2)
├── assignment-1-openmp/
│   ├── convd.c          # Sequential + OpenMP
│   └── Makefile
└── assignment-2-mpi-hybrid/
    ├── convd_hybrid.c   # Sequential + OpenMP + MPI + Hybrid
    └── Makefile
```

Assignment 1 built the foundation (chunked I/O, cache-aligned memory, OpenMP). Assignment 2 extended it across nodes (MPI, hybrid MPI+OpenMP, stride support, larger-scale benchmarking).

---

## Build & run

**Assignment 1 (OpenMP):**
```bash
cd assignment-1-openmp && make
./convd -H 1000 -W 1000 -kH 3 -kW 3
```

**Assignment 2 (MPI + Hybrid):**
```bash
cd assignment-2-mpi-hybrid && make
mpirun -np 4 ./convd -H 1000 -W 1000 -kH 3 -kW 3 -sH 1 -sW 1
```

To switch implementations (sequential / OpenMP / MPI / Hybrid) inside `convd_hybrid.c`, comment/uncomment the relevant block and recompile.

---

## Author

**Sukhman Singh Dhillon** — BAdvCompSc (AI), UWA
[GitHub](https://github.com/Sukhmandhillon2006) · [LinkedIn](https://www.linkedin.com/in/sukhman-dhillon-7b989a272)
