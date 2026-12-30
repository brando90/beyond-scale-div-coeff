"""Dynamic multi-host LPT work-stealing GPU queue supervisor for Experiment 17.

Coordinates safely across SNAP hosts via atomic POSIX mkdir claims on shared DFS:
  - Uses ONLY 100% empty GPUs (memory.used < 500 MiB AND 0 active compute processes on that GPU UUID).
  - Never shares a GPU or disturbs existing user/sibling jobs.
  - Pins H17-B1 wall-clock timing benchmark jobs (gpt2_n20__*) strictly to --host_role primary (mercury2 RTX A4000)
    so 0-epoch vs 5-epoch speedup measurements are 100% single-hardware apples-to-apples.
  - Helper hosts (--host_role helper, e.g. skampere2 H200 / skampere3 B200) steal non-timing jobs whenever an
    empty GPU opens up, and exit cleanly once all jobs complete.
"""
from __future__ import annotations

import argparse
import os
import socket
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
    apps_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True,
    )
    busy_uuids = {line.strip() for line in apps_out.strip().splitlines() if line.strip()}

    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    free = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            idx, uuid, mem = int(parts[0]), parts[1], int(parts[2])
            if mem < mem_threshold_mib and uuid not in busy_uuids:
                free.append(idx)
    return free


def build_lpt_jobs(runner: Path, cache_dir: Path, out_dir: Path, raw_hess_dir: Path) -> list[tuple[str, bool, list[str], list[str]]]:
    """Return list of (job_name, primary_only, expected_json_names, cmd_args)."""
    jobs: list[tuple[str, bool, list[str], list[str]]] = []

    # 1. Qwen2.5-0.5B (10 jobs, non-timing -> stealable by any empty GPU)
    for c in REAL_8_PLUS_2:
        jobs.append((
            f"qwen25__{c}",
            False,
            [f"qwen25_0p5b__{c}__ep5__n15.json", f"qwen25_0p5b__{c}__ep0__n15.json"],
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

    # 2. GPT-2 N=20 across all 11 real corpora (11 jobs, PRIMARY ONLY for H17-B1 RTX A4000 timing parity)
    for c in REAL_11:
        jobs.append((
            f"gpt2_n20__{c}",
            True,
            [
                f"gpt2__{c}__ep5__n20.json",
                f"gpt2__{c}__ep0__n20.json",
                f"gpt2__{c}__ep5__n15.json",
                f"gpt2__{c}__ep0__n15.json",
            ],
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

    # 3. Fixed-corpus batching control (4 jobs, stealable)
    for cond in ["semantic_clustered", "length_sorted", "source_homogeneous", "uniform_interleaved"]:
        jobs.append((
            f"batching__{cond}",
            False,
            [f"batching__{cond}__ep5__n20.json"],
            [
                str(runner), "--mode", "batching",
                "--cache_dir", str(cache_dir),
                "--out_dir", str(out_dir),
                "--raw_hess_dir", str(raw_hess_dir),
                "--conditions", cond,
                "--max_batches", "20",
            ],
        ))

    # 4. Zero-XOR GINC 17 conditions (1 job, stealable)
    ginc_labels = (
        [f"variety_K{k}" for k in (1, 2, 5, 10, 20)]
        + [f"dup_K{k}" for k in (1, 2, 5, 10, 20)]
        + [f"disparity_eps{e}" for e in (0.0, 0.25, 0.5, 1.0)]
        + [f"balance_p{p}" for p in (0.5, 0.85, 0.99)]
    )
    jobs.append((
        "ginc_all17",
        False,
        [f"ginc__{lbl}__ep5__n15.json" for lbl in ginc_labels],
        [
            str(runner), "--mode", "ginc",
            "--out_dir", str(out_dir),
            "--raw_hess_dir", str(raw_hess_dir),
        ],
    ))

    # 5. GPT-2 N=15 on lb, ub (2 jobs, PRIMARY ONLY to keep GPT-2 table on matched RTX A4000)
    for c in ["lb", "ub"]:
        jobs.append((
            f"gpt2_n15__{c}",
            True,
            [f"gpt2__{c}__ep5__n15.json", f"gpt2__{c}__ep0__n15.json"],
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

    # 6. Pythia-160M N=15 across 8 real + lb, ub (10 jobs, stealable)
    for c in REAL_8_PLUS_2:
        jobs.append((
            f"pythia160m__{c}",
            False,
            [f"pythia160m__{c}__ep5__n15.json", f"pythia160m__{c}__ep0__n15.json"],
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

    # 7. GPT-2 Untied N=15 across 8 real + lb, ub (10 jobs, stealable)
    for c in REAL_8_PLUS_2:
        jobs.append((
            f"gpt2_untied__{c}",
            False,
            [f"gpt2_untied__{c}__ep5__n15.json", f"gpt2_untied__{c}__ep0__n15.json"],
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


def try_claim_job(claims_dir: Path, jname: str, host: str) -> bool:
    cpath = claims_dir / jname
    try:
        os.mkdir(cpath)
        (cpath / "owner.txt").write_text(f"{host} pid={os.getpid()} ts={time.time()}\n")
        return True
    except FileExistsError:
        return False


def release_failed_claim(claims_dir: Path, jname: str) -> None:
    cpath = claims_dir / jname
    try:
        for f in cpath.glob("*"):
            f.unlink()
        cpath.rmdir()
    except OSError:
        pass


def job_outputs_exist(out_dir: Path, expected_files: list[str]) -> bool:
    return all((out_dir / fn).exists() for fn in expected_files)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python_bin", type=Path, required=True)
    ap.add_argument("--runner", type=Path, required=True)
    ap.add_argument("--cache_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--raw_hess_dir", type=Path, required=True)
    ap.add_argument("--logs_dir", type=Path, required=True)
    ap.add_argument("--claims_dir", type=Path, default=None)
    ap.add_argument("--host_role", choices=["primary", "helper"], default="primary")
    ap.add_argument("--max_gpus", type=int, default=9)
    args = ap.parse_args()

    host = socket.gethostname().split(".")[0]
    claims_dir = args.claims_dir or (args.logs_dir.parent / "claims")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.raw_hess_dir.mkdir(parents=True, exist_ok=True)
    args.logs_dir.mkdir(parents=True, exist_ok=True)
    claims_dir.mkdir(parents=True, exist_ok=True)

    jobs = build_lpt_jobs(args.runner, args.cache_dir, args.out_dir, args.raw_hess_dir)
    total_jobs = len(jobs)
    running: dict[int, tuple[subprocess.Popen, str, Path, object]] = {}
    attempts: dict[str, int] = {}
    failed_perm: list[str] = []
    t0 = time.time()
    sup_log = args.logs_dir / f"queue_supervisor_{host}.log"

    def log_msg(msg: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        line = f"[{stamp} | {host}:{args.host_role}] (+{time.time() - t0:6.1f}s) {msg}"
        print(line, flush=True)
        with open(sup_log, "a") as lf:
            lf.write(line + "\n")

    log_msg(f"Supervisor start: {total_jobs} total jobs in manifest, max_gpus={args.max_gpus}")

    while True:
        # 1. Harvest finished local child processes
        for g in list(running.keys()):
            proc, jname, lpath, fh = running[g]
            rc = proc.poll()
            if rc is not None:
                fh.close()
                del running[g]
                n_jsons = len(list(args.out_dir.glob("*.json")))
                if rc == 0:
                    log_msg(f"DONE {jname} on GPU {g} (jsons={n_jsons}/129)")
                else:
                    att = attempts.get(jname, 1)
                    log_msg(f"FAIL {jname} on GPU {g} rc={rc} attempt={att} (see {lpath})")
                    release_failed_claim(claims_dir, jname)
                    if att >= 2:
                        failed_perm.append(jname)

        # 2. Check global completion across all 48 jobs (129 JSONs)
        all_done = all(job_outputs_exist(args.out_dir, exp_files) for _, _, exp_files, _ in jobs)
        if all_done and not running:
            n_jsons = len(list(args.out_dir.glob("*.json")))
            log_msg(f"ALL JOBS COMPLETE GLOBALLY: jsons={n_jsons}/129, local_perm_fails={len(failed_perm)}")
            break

        # If helper and all non-primary jobs are already claimed or done and nothing running locally, exit cleanly
        if args.host_role == "helper" and not running:
            unclaimed_stealable = [
                jname for jname, p_only, exp_f, _ in jobs
                if (not p_only) and (not job_outputs_exist(args.out_dir, exp_f)) and not (claims_dir / jname).exists()
            ]
            if not unclaimed_stealable:
                log_msg("Helper exiting cleanly: 0 unclaimed stealable jobs remain.")
                break

        # 3. Dispatch onto verified 100%-empty GPUs
        if len(running) < args.max_gpus:
            empty_gpus = [g for g in query_empty_gpus(500) if g not in running]
            for g in empty_gpus:
                if len(running) >= args.max_gpus:
                    break
                claimed_job = None
                iter_jobs = list(reversed(jobs)) if args.host_role == "helper" else jobs
                for jname, p_only, exp_f, cmd_args in iter_jobs:
                    if p_only and args.host_role != "primary":
                        continue
                    if jname in failed_perm or job_outputs_exist(args.out_dir, exp_f):
                        continue
                    if try_claim_job(claims_dir, jname, host):
                        claimed_job = (jname, cmd_args)
                        break
                if claimed_job is None:
                    break
                jname, cmd_args = claimed_job
                attempts[jname] = attempts.get(jname, 0) + 1
                lpath = args.logs_dir / f"job_{host}_{jname}_att{attempts[jname]}.log"
                fh = open(lpath, "w")
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = str(g)
                env["PYTHONNOUSERSITE"] = "1"
                env.pop("PYTHONPATH", None)
                proc = subprocess.Popen([str(args.python_bin)] + cmd_args, stdout=fh, stderr=subprocess.STDOUT, env=env)
                running[g] = (proc, jname, lpath, fh)
                log_msg(f"LAUNCH {jname} on GPU {g} pid={proc.pid} (local_running={len(running)})")
                time.sleep(2.0)

        time.sleep(20.0)

    if args.host_role == "primary":
        n_jsons = len(list(args.out_dir.glob("*.json")))
        if failed_perm or n_jsons < 129:
            sys.exit(1)


if __name__ == "__main__":
    main()
