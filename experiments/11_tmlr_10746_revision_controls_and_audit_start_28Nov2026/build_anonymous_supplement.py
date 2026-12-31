"""Deterministic builder and double-blind leak scanner for tmlr_10746_anonymous_supplementary.zip.

Preserve the earlier controls, refresh Experiments 17–19, and include the
anonymized diversity package and tests for replay from an extracted archive.
"""
from __future__ import annotations

import argparse
import io
import json
import posixpath
import re
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

REPO = Path(__file__).resolve().parents[2]
EXP11 = REPO / "experiments" / "11_tmlr_10746_revision_controls_and_audit_start_28Nov2026"
EXP17 = REPO / "experiments" / "17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026"
EXP18 = REPO / "experiments" / "18_matched_token_order_and_domain_separation_start_30Dec2026"
EXP19 = REPO / "experiments" / "19_prospective_task2vec_selection_fresh_domain_pairs_start_31Dec2026"
ZIP_PATH = EXP11 / "tmlr_10746_anonymous_supplementary.zip"
ARCHIVE_LIMIT = 12 * 1024 * 1024
ZIP_TIMESTAMP = (2026, 12, 31, 12, 0, 0)
ZIP_MODE = 0o100644 << 16

FORBIDDEN_PATTERNS = [
    r"brando90",
    r"brando9\b",
    r"brandomiranda",
    r"brandojazz",
    r"brando\.science",
    r"brando@vals",
    r"\bmiranda\b",
    r"alylee15",
    r"alycialee",
    r"sjsundar",
    r"sudharsansundar",
    r"eobbad",
    r"allyc\b",
    r"rschaef\b",
    r"rylanschaeffer",
    r"sanmi@",
    r"\bkoyejo\b",
    r"2306\.13840",
    r"DMLR\s*@\s*ICLR",
    r"7b80a13",
    r"3992185",
    r"3445f84",
    r"3f35bd5",
    r"926870d",
    r"\b(?:9718ef9|76254fb|0ff3786)[0-9a-f]*\b",
    r"\b(?:270656b|6db820b|3b2e16f|2efc08b)[0-9a-f]*\b",
    r"QA_codex",
    r"QA_agy",
    r"ICML\W*2027",
    r"Stanford\s+Network\s+Analysis",
    r"\bSNAP\b",
    r"\bmercury[12]\b",
    r"\bskampere[123]\b",
    r"whale\.stanford",
    r"/dfs/scratch0/",
    r"/lfs/mercury",
    r"/lfs/skampere",
    r"(?:/Users/|/home/|/lfs/|/dfs/)[\w.-]+",
    r"[A-Za-z]:\\Users\\",
    r"\bbeyond-scale-div-coeff\b",
]
FORBIDDEN_RE = re.compile("|".join(FORBIDDEN_PATTERNS), re.IGNORECASE)

SECTION3_13_README_BULLET = (
    "- `section3_13_controls/` & `src/diversity/`: Clean-coefficient held-out cross-entropy re-test "
    "(`clean_ce_retest/`), fixed-composition cluster-subset and topic/length-matched manipulation gates "
    "(`fixed_composition_cluster/`, `topic_length_matched_gate/`), GPT-2 token-embedding (`wte`) support "
    "anatomy (`wte_layer_anatomy/`), pre-registered 129-run cross-probe weight-tying, 0-epoch frozen-probe, "
    "zero-XOR GINC, and fixed-corpus cross-domain Fisher regime study (`cross_probe_ablation_and_regimes/`), "
    "package-importable `src/diversity/` mirror of `code/`, and tests in `section3_13_controls/tests/`."
)
EXP18_README_BULLET = (
    "- `exp18/` contains the matched token-order protocol (project link and venue form omitted), "
    "collection and analysis scripts, receipts, distances, quartet contrasts and summary. "
    "Run `python3 -m pytest -q` from the extracted archive root to include `tests/test_exp18_order.py` "
    "and the earlier controls. Run `python3 exp18/verify_numbers.py` for offline replay from distances and `python3 exp18/plot.py` to plot them. Collecting new "
    "vectors requires the original input caches, cached model and a GPU. The archive omits the ten "
    "raw vector files. Recomputing distances from vectors requires those files."
)
EXP19_README_BULLET = (
    "- [Experiment 19](exp19/REPLAY.md) contains the prospective selection preregistration, "
    "primary and common-hardware summaries, sanitized receipts, and offline replay. "
    "Run `python3 exp19/verify_numbers.py --bundle` from the extracted root."
)


def sanitize_prereg_for_anonymous_zip(md_text: str) -> str:
    if "\n## 5. Accurate Venue" in md_text:
        md_text = md_text.split("\n## 5. Accurate Venue", 1)[0].rstrip() + "\n"
    lines = []
    for line in md_text.splitlines():
        if (
            "github.com/brando90" in line
            or line.startswith("**International Conference on Machine Learning (ICML) 2027 form answer")
            or re.search(r"ICML\W*2027", line, re.IGNORECASE)
        ):
            continue
        line = re.sub(
            r";\s*workshop precursor at Data-centric Machine Learning Research,\s*DMLR\s*@\s*ICLR\s*2024,\s*`?arXiv:2306\.13840`?",
            "",
            line,
        )
        line = re.sub(r"\s*\(`7b80a13`\)", "", line)
        line = re.sub(
            r"Independent Senior Area Chair review \(`QA_codex_personal_12-28-2026\.md` `M6` & `Section 7`\)",
            "Pre-submission methodological audit",
            line,
        )
        line = re.sub(r"resolving Codex `M6` &\s*", "resolving ", line)
        line = re.sub(r"\s*&\s*Codex `Section 7`", "", line)
        line = re.sub(
            r"Stanford Network Analysis Project \(`mercury2`\)",
            "anonymous research cluster (NVIDIA RTX A4000 GPUs)",
            line,
        )
        line = re.sub(
            r"Stanford Network Analysis Project `mercury2`",
            "anonymous research cluster (NVIDIA RTX A4000 GPUs)",
            line,
        )
        lines.append(line)
    return "\n".join(lines) + "\n"


def update_zip_readme(readme_text: str) -> str:
    # Replace the old generated bullets on each rebuild, including the earlier test count.
    readme_text = re.sub(r"(?m)^- (?:`(?:section3_13_controls|exp18)/`|\[Experiment 19\]).*\n?", "", readme_text)
    bullets = "\n".join((SECTION3_13_README_BULLET, EXP18_README_BULLET, EXP19_README_BULLET))
    target = "- `outputs/`: Per-corpus and per-experiment raw JSON outputs (`a2/`, `a3/`, `a4/`, `a5/`, `a6/`)."
    if target in readme_text:
        return readme_text.replace(target, target + "\n" + bullets, 1)
    return readme_text.rstrip() + "\n" + bullets + "\n"


def exp19_entries() -> list[tuple[str, bytes]]:
    plan = sanitize_prereg_for_anonymous_zip((EXP19 / "PREREG.md").read_text())
    plan = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", plan)
    plan = re.sub(
        r"\(\x60https://huggingface\.co/[^\x60]+\x60\)", "(`EleutherAI/pile`)", plan
    )
    plan = plan.replace("free SNAP mercury2 RTX A4000 GPUs", "free NVIDIA RTX A4000 GPUs")
    plan = plan.replace("`results.md`", "`REPLAY.md`")
    entries = [("exp19/PREREG.md", plan.encode("utf-8"))]
    for name in ("REPLAY.md", "analyze.py", "verify_numbers.py", "summary.json", "summary_sensitivity_h200_m8.json"):
        entries.append((f"exp19/{name}", (EXP19 / name).read_bytes()))

    # Keep only the public provenance and measurements used by the offline verifier.
    fields = {
        "train": ("seed", "tokens", "test_ce", "ce", "c4_ce", "gpu"),
        "t2v": ("gpu", "torch", "transformers", "vectors"),
        "t2v_sensitivity_h200_m8": ("gpu", "torch", "transformers", "vectors"),
    }
    receipts = {}
    for group, keys in fields.items():
        levels = (8,) if group == "t2v_sensitivity_h200_m8" else range(1, 9)
        receipts[group] = []
        for pair in (1, 2):
            for r in range(3):
                for m in levels:
                    path = EXP19 / "receipts" / group / f"p{pair}_r{r}_m{m}.json"
                    row = json.loads(path.read_text())
                    if (row["pair"], row["r"], row["m"]) != (pair, r, m):
                        raise ValueError(f"Experiment 19 receipt does not match its cell: {path.name}")
                    receipts[group].append({k: row[k] for k in ("pair", "r", "m", *keys)})
    entries.append(("exp19/receipts.json", (json.dumps(receipts, indent=2) + "\n").encode("utf-8")))
    test = "tests/test_exp19_selection.py"
    entries.append((test, (REPO / test).read_bytes()))
    return entries


def build_and_verify(base: Path = ZIP_PATH, output: Path = ZIP_PATH) -> None:
    if not base.is_file():
        raise FileNotFoundError(f"Base supplement zip missing: {base}")

    kept: list[tuple[str, bytes]] = []
    code_files: dict[str, bytes] = {}
    with zipfile.ZipFile(base, "r") as zf:
        for name in zf.namelist():
            if name.startswith(("exp18/", "exp19/")) or name in (
                "tests/test_exp18_order.py", "tests/test_exp19_selection.py",
            ):
                continue
            if name.startswith("section3_13_controls/cross_probe_ablation_and_regimes/"):
                continue
            if name.startswith("section3_13_controls/tests/"):
                continue
            if name.startswith("src/diversity/"):
                continue
            raw = zf.read(name)
            if name == "section3_13_controls/wte_layer_anatomy/analyze_and_plot_exp16.py":
                raw = raw.replace(b"extracted from SNAP Exp 11", b"extracted from Exp 11")
            if name == "README.md":
                raw = update_zip_readme(raw.decode("utf-8")).encode("utf-8")
            if name.startswith("code/") and name.endswith(".py"):
                code_files[Path(name).name] = raw
            kept.append((name, raw))

    # Mirror anonymized `code/*.py` under `src/diversity/*.py` so `pytest -q` works out of the box
    for required in ("task2vec.py", "utils.py"):
        if required not in code_files:
            raise ValueError(f"Base supplement missing anonymized code/{required}")
    for fn_name, raw in sorted(code_files.items()):
        kept.append((f"src/diversity/{fn_name}", raw))

    # Add Exp 17 files and the earlier deterministic test modules.
    prefix = "section3_13_controls/cross_probe_ablation_and_regimes"
    prereg_anon = sanitize_prereg_for_anonymous_zip((EXP17 / "PREREG.md").read_text())
    kept.append((f"{prefix}/PREREG_ANONYMOUS.md", prereg_anon.encode("utf-8")))
    kept.append((f"{prefix}/run_exp17_gpu.py", (EXP17 / "run_exp17_gpu.py").read_bytes()))
    kept.append((f"{prefix}/analyze_and_plot_exp17.py", (EXP17 / "analyze_and_plot_exp17.py").read_bytes()))
    for test_name in (
        "test_div_coeff_disjoint_and_ci.py",
        "test_exp16_wte_anatomy.py",
        "test_exp17_cross_probe_and_regimes.py",
    ):
        kept.append((
            f"section3_13_controls/tests/{test_name}",
            (REPO / "tests" / test_name).read_bytes(),
        ))

    out_dir = EXP17 / "outputs"
    if out_dir.exists():
        for fn in sorted(out_dir.glob("*.json")) + sorted(out_dir.glob("*.csv")):
            kept.append((f"{prefix}/outputs/{fn.name}", fn.read_bytes()))
        runs_dir = out_dir / "runs"
        if runs_dir.exists():
            for fn in sorted(runs_dir.glob("*.json")):
                kept.append((f"{prefix}/outputs/runs/{fn.name}", fn.read_bytes()))

    # Explicit allowlist excludes raw inputs, local launch scripts and working notes.
    plan = sanitize_prereg_for_anonymous_zip((EXP18 / "PREREG.md").read_text())
    kept.append(("exp18/PREREG.md", plan.encode("utf-8")))
    for filename in (
        "collect.py", "analyze.py", "plot.py", "verify_numbers.py", "receipts.json",
        "distances.json", "summary.json", "quartets.csv",
    ):
        kept.append((f"exp18/{filename}", (EXP18 / filename).read_bytes()))
    test_path = "tests/test_exp18_order.py"
    kept.append((test_path, (REPO / test_path).read_bytes()))
    kept.extend(exp19_entries())

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in kept:
            zi = zipfile.ZipInfo(filename=name, date_time=ZIP_TIMESTAMP)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 3
            zi.external_attr = ZIP_MODE
            zout.writestr(zi, data)

    verify_archive(buf)
    output.write_bytes(buf.getvalue())
    print(f"BUILT {output.name}: {len(kept)} entries, {output.stat().st_size} bytes.")


def verify_archive(source) -> None:
    """Check written members, relative documentation links, and neutral ZIP metadata."""
    with zipfile.ZipFile(source) as archive:
        members = archive.infolist()
        names = set(archive.namelist())
        if archive.comment or len(names) != len(members):
            raise ValueError("Unexpected archive comment or duplicate member")
        if sum(m.file_size for m in members) >= ARCHIVE_LIMIT:
            raise ValueError("Expanded supplement reaches the 12 MiB limit")
        required = {
            "README.md", "exp19/PREREG.md", "exp19/REPLAY.md", "exp19/analyze.py", "exp19/summary.json",
            "exp19/summary_sensitivity_h200_m8.json", "exp19/receipts.json", "exp19/verify_numbers.py",
            "tests/test_exp19_selection.py",
        }
        if required - names:
            raise ValueError(f"Missing archive members: {sorted(required - names)}")
        for member in members:
            name = member.filename
            if any(part in ("", ".", "..") for part in name.split("/")) or re.search(r"[:\\]", name):
                raise ValueError(f"Invalid archive member path: {name!r}")
            if (member.date_time != ZIP_TIMESTAMP or member.create_system != 3
                    or member.external_attr != ZIP_MODE or member.extra or member.comment):
                raise ValueError(f"Unexpected ZIP member metadata: {name}")
            text = archive.read(member).decode("utf-8")
            if FORBIDDEN_RE.search(unquote(name)) or FORBIDDEN_RE.search(unquote(text)):
                raise ValueError(f"Anonymity leak in {name}")
            if name.endswith(".md"):
                for link in re.findall(r"\]\(([^)]+)\)", text):
                    parsed = urlsplit(link)
                    if name.startswith("exp19/") and (parsed.scheme or parsed.netloc):
                        raise ValueError(f"External link in {name}")
                    if parsed.scheme or parsed.netloc or not parsed.path:
                        continue
                    target = posixpath.normpath(posixpath.join(posixpath.dirname(name), unquote(parsed.path)))
                    if target not in names and not any(n.startswith(target + "/") for n in names):
                        raise ValueError(f"Missing link target in {name}: {link}")
        print(f"VERIFIED {len(names)} members, local Markdown links, neutral metadata and anonymity scan.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ZIP_PATH)
    parser.add_argument("--output", type=Path, default=ZIP_PATH)
    parser.add_argument("--check", type=Path, help="check an existing archive without rebuilding")
    args = parser.parse_args()
    if args.check:
        verify_archive(args.check)
    else:
        build_and_verify(args.base, args.output)
