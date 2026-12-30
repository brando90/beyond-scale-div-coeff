"""Deterministic builder and double-blind leak scanner for tmlr_10746_anonymous_supplementary.zip.

Preserves all existing Exp 11–16 archive entries while adding Exp 17 (cross-probe/untied anatomy,
0-epoch ablation, and zero-XOR/cross-domain Fisher regimes), exposing `src/diversity/` and all 11
deterministic tests so `pytest -q` runs out of the box from an extracted archive, normalizing ZIP
timestamps/metadata, and enforcing zero author/host/preprint/commit leaks.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXP11 = REPO / "experiments" / "11_tmlr_10746_revision_controls_and_audit_start_28Nov2026"
EXP17 = REPO / "experiments" / "17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026"
ZIP_PATH = EXP11 / "tmlr_10746_anonymous_supplementary.zip"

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
    r"QA_codex",
    r"QA_agy",
    r"ICML\s*2027",
    r"Stanford\s+Network\s+Analysis",
    r"\bmercury[12]\b",
    r"\bskampere[123]\b",
    r"whale\.stanford",
    r"/dfs/scratch0/",
    r"/lfs/mercury",
    r"/lfs/skampere",
]
FORBIDDEN_RE = re.compile("|".join(FORBIDDEN_PATTERNS), re.IGNORECASE)

SECTION3_13_README_BULLET = (
    "- `section3_13_controls/` & `src/diversity/`: Clean-coefficient held-out cross-entropy re-test "
    "(`clean_ce_retest/`), fixed-composition cluster-subset and topic/length-matched manipulation gates "
    "(`fixed_composition_cluster/`, `topic_length_matched_gate/`), GPT-2 token-embedding (`wte`) support "
    "anatomy (`wte_layer_anatomy/`), pre-registered 129-run cross-probe weight-tying, 0-epoch frozen-probe, "
    "zero-XOR GINC, and fixed-corpus cross-domain Fisher regime study (`cross_probe_ablation_and_regimes/`), "
    "package-importable `src/diversity/` mirror of `code/`, and all 11 passing deterministic unit tests "
    "(`section3_13_controls/tests/`, runnable via `pytest -q` directly from the extracted archive root)."
)


def sanitize_prereg_for_anonymous_zip(md_text: str) -> str:
    if "\n## 5. Accurate Venue" in md_text:
        md_text = md_text.split("\n## 5. Accurate Venue", 1)[0].rstrip() + "\n"
    lines = []
    for line in md_text.splitlines():
        if "github.com/brando90" in line:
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
    if "section3_13_controls/" in readme_text:
        return readme_text
    target = "- `outputs/`: Per-corpus and per-experiment raw JSON outputs (`a2/`, `a3/`, `a4/`, `a5/`, `a6/`)."
    if target in readme_text:
        return readme_text.replace(target, target + "\n" + SECTION3_13_README_BULLET, 1)
    return readme_text.rstrip() + "\n" + SECTION3_13_README_BULLET + "\n"


def build_and_verify() -> None:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Base supplement zip missing: {ZIP_PATH}")

    kept: list[tuple[str, bytes]] = []
    code_files: dict[str, bytes] = {}
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for name in zf.namelist():
            if name.startswith("section3_13_controls/cross_probe_ablation_and_regimes/"):
                continue
            if name.startswith("section3_13_controls/tests/"):
                continue
            if name.startswith("src/diversity/"):
                continue
            raw = zf.read(name)
            if name == "README.md":
                raw = update_zip_readme(raw.decode("utf-8")).encode("utf-8")
            if name.startswith("code/") and name.endswith(".py"):
                code_files[Path(name).name] = raw
            kept.append((name, raw))

    # Mirror anonymized `code/*.py` under `src/diversity/*.py` so `pytest -q` works out of the box
    for fn_name, raw in sorted(code_files.items()):
        kept.append((f"src/diversity/{fn_name}", raw))

    # Add Exp 17 files and all 3 deterministic test modules (11 tests total)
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

    # Verify zero forbidden tokens across ALL entries before overwriting
    leaks = []
    for name, data in kept:
        if FORBIDDEN_RE.search(name):
            leaks.append(f"FILENAME LEAK: {name}")
        text = data.decode("utf-8", errors="ignore")
        m = FORBIDDEN_RE.search(text)
        if m:
            leaks.append(f"CONTENT LEAK in {name}: matched '{m.group(0)}'")
    if leaks:
        raise RuntimeError("Anonymity leak scan FAILED:\n" + "\n".join(leaks[:20]))

    buf = io.BytesIO()
    fixed_dt = (2026, 12, 29, 12, 0, 0)
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in kept:
            zi = zipfile.ZipInfo(filename=name, date_time=fixed_dt)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zout.writestr(zi, data)

    ZIP_PATH.write_bytes(buf.getvalue())
    print(f"BUILT {ZIP_PATH.name}: {len(kept)} entries, {ZIP_PATH.stat().st_size} bytes, 0 leaks.")


if __name__ == "__main__":
    build_and_verify()
