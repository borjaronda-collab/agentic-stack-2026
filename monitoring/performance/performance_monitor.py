"""
Performance Monitor: CPU, memory, and agent-specific performance profiling.
"""

from __future__ import annotations

import cProfile
import io
import pstats
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator


@dataclass
class PerformanceSnapshot:
    """A point-in-time performance snapshot."""

    timestamp: float = field(default_factory=time.time)
    cpu_time_ms: float = 0.0
    wall_time_ms: float = 0.0
    memory_peak_mb: float = 0.0
    memory_current_mb: float = 0.0
    top_allocations: list[str] = field(default_factory=list)


@dataclass
class ProfileResult:
    """Result from a profiling session."""

    name: str
    wall_time_ms: float
    cpu_time_ms: float
    memory_peak_mb: float
    top_functions: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{self.name}: wall={self.wall_time_ms:.0f}ms, "
            f"cpu={self.cpu_time_ms:.0f}ms, "
            f"mem_peak={self.memory_peak_mb:.1f}MB"
        )


class PerformanceMonitor:
    """Agent performance monitoring with CPU and memory profiling."""

    @contextmanager
    def profile(self, name: str, enable_memory: bool = True) -> Generator[None, None, None]:
        """Profile a code block for CPU and memory usage."""
        profiler = cProfile.Profile()
        if enable_memory:
            tracemalloc.start()
        wall_start = time.perf_counter()

        profiler.enable()
        try:
            yield
        finally:
            profiler.disable()
            wall_elapsed = (time.perf_counter() - wall_start) * 1000

            # CPU stats
            stream = io.StringIO()
            stats = pstats.Stats(profiler, stream=stream)
            stats.sort_stats("cumulative")
            stats.print_stats(10)

            # Memory stats
            peak_mb = 0.0
            if enable_memory:
                current, peak = tracemalloc.get_traced_memory()
                peak_mb = peak / 1024 / 1024
                tracemalloc.stop()

            result = ProfileResult(
                name=name,
                wall_time_ms=wall_elapsed,
                cpu_time_ms=wall_elapsed,
                memory_peak_mb=peak_mb,
            )
            print(result.summary())

    @contextmanager
    def timer(self, label: str = "") -> Generator[dict[str, float], None, None]:
        """Simple wall-clock timer context manager."""
        result: dict[str, float] = {}
        start = time.perf_counter()
        try:
            yield result
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            result["elapsed_ms"] = elapsed
            if label:
                print(f"⏱ {label}: {elapsed:.1f}ms")


if __name__ == "__main__":
    monitor = PerformanceMonitor()

    with monitor.timer("Sample computation") as t:
        total = sum(i ** 2 for i in range(100000))
    print(f"Result: {total}, Time: {t['elapsed_ms']:.1f}ms")

    with monitor.profile("Heavy computation"):
        data = [i ** 0.5 for i in range(500000)]
