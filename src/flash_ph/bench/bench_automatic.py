"""Times of automatic Rips and Čech diagrams on CUDA, as a table for the README.

    python -m flash_ph.bench.bench_automatic

Each entry is the median of five calls after one to compile the kernels. A cutoff is an edge
length. Čech diagrams use half of it as radius, so both filtrations have the same edges.
"""
from __future__ import annotations

import math
from statistics import median
import time

import torch

from flash_ph import cech_persistence, rips_persistence


def clouds():
    """Names, points, cutoffs and highest dimensions."""
    generator = torch.Generator().manual_seed(0)

    def cube(n, d):
        return torch.rand(n, d, generator=generator)

    def torus(n):
        angle = 2 * math.pi * cube(n, 2)
        return torch.cat((angle.cos(), angle.sin()), 1)

    def sphere(n, noise):
        x = torch.randn(n, 3, generator=generator)
        return x / x.norm(dim=1, keepdim=True) + noise * torch.randn(n, 3, generator=generator)

    yield "sphere with noise, 1,000 points", sphere(1000, .05), math.inf, 2
    yield "sphere with noise, 100,000 points", sphere(100_000, .05), math.inf, 1
    yield "plane, normal distribution, 100,000 points", (
        torch.randn(100_000, 2, generator=generator)), math.inf, 1
    yield "torus in 4D, 5,000 points", torus(5000), .25, 2
    yield "torus in 4D, 200,000 points", torus(200_000), .04, 2
    yield "cube, 20,000 points", cube(20_000, 3), .12, 2
    yield "cube, 100,000 points", cube(100_000, 3), .06, 2
    yield "5D cube, 5,000 points", cube(5000, 5), .45, 2
    yield "9D cube, 1,000 points", cube(1000, 9), .9, 2
    yield "cube, 20,000 points", cube(20_000, 3), math.inf, 2
    yield "4D cube, 20,000 points", cube(20_000, 4), math.inf, 2


def milliseconds(function, *args) -> float:
    function(*args)
    times = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function(*args)
        torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - start))
    return median(times)


def main() -> None:
    print("| Points | Cutoff | Rips H0-H1 | Rips H0-H2 | Čech H0-H1 | Čech H0-H2 |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, points, cutoff, most in clouds():
        points = points.cuda()
        row = [name, "none" if cutoff == math.inf else f"{cutoff:g}"]
        for function, limit in ((rips_persistence, cutoff), (cech_persistence, cutoff / 2)):
            for max_dim in (1, 2):
                row.append("" if max_dim > most else (
                    f"{milliseconds(function, points, limit, max_dim):.0f} ms"))
        print("|", " | ".join(row), "|", flush=True)


if __name__ == "__main__":
    main()
