"""Dynamic LPT work-stealing GPU queue supervisor for Experiment 17.

Assigns atomic jobs strictly to empty GPUs (memory.used < 500 MiB), never sharing a GPU
or disturbing existing jobs, and exits cleanly once all 48 atomic jobs (129 JSON records) succeed.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REAL_11 = [
    "uspto",
    "pubmed",
    "uspto_pubmed_mix",
    "wikitext103",
    "fineweb_edu",
    "c4",
    "the_pile",
    "dolma",
    "openwebtext",
    "fineweb",
    "slimpajama",
]
REAL_8_PLUS_2 = [
    "uspto",
    "pubmed",
    "uspto_pubmed_mix",
    "wikitext103",
    "fineweb_edu",
    "c4",
    "openwebtext",
    "fineweb",
    "lb",
    "ub",
]


def query_empty_gpus(mem_threshold_mib: int = 500) -> list[int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    free = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and int(parts[1]) < mem_threshold_mib:
            free.append(int(parts[0]))
    return free


def build_lpt_jobs(runner: Path, cache_dir: Path, out_dir: Path, raw_hess_dir: Path) -> list[tuple[str, list[str]]]:
    jobs: list[tuple[str, list[str]]] = []

    # 1. Qwen2.5-0.5B (longest per-corpus jobs first: 10 jobs)
    for c in REAL_8_PLUS_2:
        jobs.append((
            f"qwen25__{c}",
            [
                str(runner), "--mode", "probe_corpus",
                "--probe", "qwen25_0p5b",
                "--cache_dir", str(cache_dir),
                "--out_dir", str(out_dir),
                "--raw_hess_dir", str(raw_hess_dir),
                "--corpora", c,
                "--epochs_list", "5", "0",
                "--max_batches", "15",
            ],
        ))

    # 2. GPT-2 N=20 across all 11 real corpora (11 jobs; each also writes n15 slice)
    for c in REAL_11:
        jobs.append((
            f"gpt2_n20__{c}",
            [
                str(runner), "--mode", "probe_corpus",
                "--probe", "gpt2",
                "--cache_dir", str(cache_dir),
                "--out_dir", str(out_dir),
                "--raw_hess_dir", str(raw_hess_dir),
                "--corpora", c,
                "--epochs_list", "5", "0",
                "--max_batches", "20",
            ],
        ))

    # 3. Fixed-corpus batching control (4 jobs, 1 condition each for max parallelism)
    for cond in ["semantic_clustered", "length_sorted", "source_homogeneous", "uniform_interleaved"]:
        jobs.append((
            f"batching__{cond}",
            [
                str(runner), "--mode", "batching",
                "--cache_dir", str(cache_dir),
                "--out_dir", str(out_dir),
                "--raw_hess_dir", str(raw_hess_dir),
                "--conditions", cond,
                "--max_batches", "20",
            ],
        ))

    # 4. Zero-XOR GINC 17 conditions (1 job)
    jobs.append((
        "ginc_all17",
        [
            str(runner), "--mode", "ginc",
            "--out_dir", str(out_dir),
            "--raw_hess_dir", str(raw_hess_dir),
        ],
    ))

    # 5. GPT-2 N=15 on lb, ub (2 jobs)
    for c in ["lb", "ub"]:
        jobs.append((
            f"gpt2_n15__{c}",
            [
                str(runner), "--mode", "probe_corpus",
                "--probe", "gpt2",
                "--cache_dir", str(cache_dir),
                "--out_dir", str(out_dir),
                "--raw_hess_dir", str(raw_hess_dir),
                "--corpora", c,
                "--epochs_list", "5", "0",
                "--max_batches", "15",
            ],
        ))

    # 6. Pythia-160M N=15 across 8 real + lb, ub (10 jobs)
    for c in REAL_8_PLUS_2:
        jobs.append((
            f"pythia160m__{c}",
            [
                str(runner), "--mode", "probe_corpus",
                "--probe", "pythia160m",
                "--cache_dir", str(cache_dir),
                "--out_dir", str(out_dir),
                "--raw_hess_dir", str(raw_hess_dir),
                "--corpora", c,
                "--epochs_list", "5", "0",
                "--max_batches", "15",
            ],
        ))

    # 7. GPT-2 Untied N=15 across 8 real + lb, ub (10 jobs)
    for c in REAL_8_PLUS_2:
        jobs.append((
            f"gpt2_untied__{c}",
            [
                str(runner), "--mode", "probe_corpus",
                "--probe", "gpt2_untied",
                "--cache_dir", str(cache_dir),
                "--out_dir", str(out_dir),
                "--raw_hess_dir", str(raw_hess_dir),
                "--corpora", c,
                "--epochs_list", "5", "0",
                "--max_batches", "15",
            ],
        ))

    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python_bin", type=Path, required=True)
    ap.add_argument("--runner", type=Path, required=True)
    ap.add_argument("--cache_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--raw_hess_dir", type=Path, required=True)
    ap.add_argument("--logs_dir", type=Path, required=True)
    ap.add_argument("--max_gpus", type=int, default=9)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.raw_hess_dir.mkdir(parents=True, exist_ok=True)
    args.logs_dir.mkdir(parents=True, exist_ok=True)

    jobs = build_lpt_jobs(args.runner, args.cache_dir, args.out_dir, args.raw_hess_dir)
    total_jobs = len(jobs)
    pending = list(jobs)
    running: dict[int, tuple[subprocess.Popen, str, Path, object]] = {}  # gpu_id -> (proc, jname, log_path, fh)
    done: list[str] = []
    attempts: dict[str, int] = {}
    failed_perm: list[str] = []
    t0 = time.time()

    def log_msg(msg: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        line = f"[{stamp}] (+{time.time() - t0:6.1f}s) {msg}"
        print(line, flush=True)
        with open(args.logs_dir / "queue_supervisor.log", "a") as lf:
            lf.write(line + "\n")

    log_msg(f"Queue start: {total_jobs} atomic jobs, max_gpus={args.max_gpus}")

    while pending or running:
        # Harvest finished processes
        for g in list(running.keys()):
            proc, jname, lpath, fh = running[g]
            rc = proc.poll()
            if rc is not None:
                fh.close()
                del running[g]
                n_jsons = len(list(args.out_dir.glob("*.json")))
                if rc == 0:
                    done.append(jname)
                    log_msg(f"DONE {jname} on GPU {g} (done={len(done)}/{total_jobs}, jsons={n_jsons}/129)")
                else:
                    att = attempts.get(jname, 1)
                    log_msg(f"FAIL {jname} on GPU {g} rc={rc} attempt={att} (see {lpath})")
                    if att < 2:
                        # Re-queue once
                        orig_cmd = next(cmd for name, cmd in jobs if name == jname)
                        pending.insert(0, (jname, orig_cmd))
                    else:
                        failed_perm.append(jname)

        # Dispatch onto verified empty GPUs
        if pending and len(running) < args.max_gpus:
            empty_gpus = [g for g in query_empty_gpus(500) if g not in running]
            while pending and empty_gpus and len(running) < args.max_gpus:
                g = empty_gpus.pop(0)
                jname, cmd_args = pending.pop(0)
                attempts[jname] = attempts.get(jname, 0) + 1
                lpath = args.logs_dir / f"job_{jname}_att{attempts[jname]}.log"
                fh = open(lpath, "w")
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = str(g)
                env["PYTHONNOUSERSITE"] = "1"
                env.pop("PYTHONPATH", None)
                proc = subprocess.Popen([str(args.python_bin)] + cmd_args, stdout=fh, stderr=subprocess.STDOUT, env=env)
                running[g] = (proc, jname, lpath, fh)
                log_msg(f"LAUNCH {jname} on GPU {g} pid={proc.pid} (running={len(running)}, pending={len(pending)})")
                # Brief stagger so nvidia-smi sees memory allocation if re-queried
                time.sleep(2.0)

        if pending or running:
            time.sleep(15.0)

    n_jsons = len(list(args.out_dir.glob("*.json")))
    log_msg(f"QUEUE COMPLETE: done={len(done)}/{total_jobs}, failed={len(failed_perm)}, jsons={n_jsons}/129")
    if failed_perm or n_jsons < 129:
        sys.exit(1)


if __name__ == "__main__":
    main()
