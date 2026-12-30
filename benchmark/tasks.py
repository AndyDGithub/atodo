"""Benchmark task definitions for atodo planning ablation study."""

import os
import re


def _read_int(path: str) -> int | None:
    """Read an integer from a file, tolerating leading/trailing whitespace and
    any trailing text (e.g. a filename appended by `wc -l /some/file`)."""
    try:
        first_token = open(path).read().strip().split()[0]
        return int(first_token)
    except Exception:
        return None

BENCH_DIR = "/tmp/atodo_bench"

# Each task: id, complexity label, prompt, verify callable (returns True if task succeeded)
TASKS = [
    {
        "id": "t1_echo_file",
        "complexity": "simple",
        "prompt": (
            f"Create a file {BENCH_DIR}/result1.txt containing exactly the text: hello_benchmark_42"
        ),
        "verify": lambda: (
            os.path.exists(f"{BENCH_DIR}/result1.txt")
            and open(f"{BENCH_DIR}/result1.txt").read().strip() == "hello_benchmark_42"
        ),
    },
    {
        "id": "t2_python_fib",
        "complexity": "medium",
        "prompt": (
            f"Write a Python script to {BENCH_DIR}/fib.py that prints each Fibonacci number "
            f"(one per line) that is less than or equal to 100. "
            f"Then run the script and save its output to {BENCH_DIR}/fib_output.txt."
        ),
        "verify": lambda: (
            os.path.exists(f"{BENCH_DIR}/fib_output.txt")
            and "89" in open(f"{BENCH_DIR}/fib_output.txt").read()
        ),
    },
    {
        "id": "t3_line_count",
        "complexity": "medium",
        "prompt": (
            f"Count the total number of non-empty lines across all .py files in "
            f"/home/andym/atodo/atodo/nodes/ "
            f"and save just the integer count to {BENCH_DIR}/linecount.txt. "
            f"Do not include blank lines. The file must contain only the number."
        ),
        "verify": lambda: (
            os.path.exists(f"{BENCH_DIR}/linecount.txt")
            and _read_int(f"{BENCH_DIR}/linecount.txt") is not None
            and _read_int(f"{BENCH_DIR}/linecount.txt") > 0
        ),
    },
]


def clean_bench_dir() -> None:
    """Remove all files from BENCH_DIR to ensure a clean slate for each run."""
    os.makedirs(BENCH_DIR, exist_ok=True)
    for fname in os.listdir(BENCH_DIR):
        fpath = os.path.join(BENCH_DIR, fname)
        if os.path.isfile(fpath):
            os.unlink(fpath)
