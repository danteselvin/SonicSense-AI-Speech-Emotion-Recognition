"""Benchmark genuine end-to-end audio inference in a fresh process."""

import argparse
import json
import os
from pathlib import Path
import platform
from time import perf_counter


def memory_mib() -> dict:
    """Measure process resident memory, including native libraries."""
    factor = 1024 * 1024
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("page_fault_count", wintypes.DWORD),
                ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                ("quota_peak_paged_pool", ctypes.c_size_t), ("quota_paged_pool", ctypes.c_size_t),
                ("quota_peak_nonpaged_pool", ctypes.c_size_t), ("quota_nonpaged_pool", ctypes.c_size_t),
                ("pagefile_usage", ctypes.c_size_t), ("peak_pagefile_usage", ctypes.c_size_t),
            ]

        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD)
        get_memory.restype = wintypes.BOOL
        counters = ProcessMemoryCounters()
        size = ctypes.sizeof(counters)
        counters.cb = size
        if not get_memory(get_process(), ctypes.byref(counters), size):
            raise ctypes.WinError()
        return {"resident": counters.working_set / factor, "peak_resident": counters.peak_working_set / factor}

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    memory = {"peak_resident": peak / (factor if platform.system() == "Darwin" else 1024)}
    if platform.system() == "Linux":
        resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
        memory["resident"] = resident_pages * os.sysconf("SC_PAGE_SIZE") / factor
    return memory


def benchmark(dataset: Path, output: Path, repetitions: int) -> dict:
    from collections import defaultdict

    manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    model_manifest = json.loads((output / "model_manifest.json").read_text(encoding="utf-8"))
    by_class = defaultdict(list)
    for entry in manifest:
        if entry["partition"] == "test":
            by_class[entry["emotion"]].append(entry)
    actors = sorted({entry["actor"] for group in by_class.values() for entry in group})
    examples = [
        min(
            (entry for entry in by_class[label] if entry["actor"] == actors[index % len(actors)]),
            key=lambda entry: entry["path"],
        )
        for index, label in enumerate(sorted(by_class))
    ]

    memory_before = memory_mib()
    started = perf_counter()
    import numpy as np
    from threadpoolctl import threadpool_limits
    from sonicsense.inference.model import SpeechModel

    imported = perf_counter()
    with threadpool_limits(limits=1):
        load_started = perf_counter()
        model = SpeechModel.load(output)
        loaded = perf_counter()
        memory_loaded = memory_mib()
        first = model.predict_file(dataset / examples[0]["path"])
        first_finished = perf_counter()
        memory_first = memory_mib()
        observations = []
        for entry in examples:
            result = model.predict_file(dataset / entry["path"])
            observations.append({
                "path": entry["path"], "actor": entry["actor"], "dataset_label": entry["emotion"], **result
            })
        timings = [
            model.predict_file(dataset / entry["path"])["processing_ms"]
            for _ in range(repetitions) for entry in examples
        ]
        memory_warm = memory_mib()

    from sonicsense.training.dataset import write_json

    write_json(output / "inference_examples.json", {
        "selection": "First path per class across held-out actors assigned in ascending round-robin order",
        "model_version": model.version, "examples": observations,
    })
    report = {
        "model": model.architecture,
        "model_version": model.version,
        "model_bytes": model_manifest["bytes"],
        "machine": {
            "system": platform.system(), "architecture": platform.machine(),
            "python": platform.python_version(), "logical_cpu_count": os.cpu_count(),
            "native_compute_threads": 1,
        },
        "latency_ms": {
            "inference_imports": (imported - started) * 1000,
            "artifact_load": (loaded - load_started) * 1000,
            "first_request": first["processing_ms"],
            "imports_through_first_result": (first_finished - started) * 1000,
            "warm_median": float(np.median(timings)),
            "warm_p95": float(np.percentile(timings, 95)),
            "warm_max": max(timings),
            "warm_repetitions": len(timings),
        },
        "memory_mib": {
            "before_ml_imports": memory_before, "after_model_load": memory_loaded,
            "after_first_request": memory_first, "after_warm_requests": memory_warm,
        },
        "scope": "Fresh local process. One request at a time. Decode, resample, features and inference included.",
    }
    write_json(output / "benchmark.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/Audio_Speech_Actors_01-24"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase2"))
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    print(json.dumps(benchmark(args.dataset, args.output, args.repetitions), indent=2))


if __name__ == "__main__":
    main()
