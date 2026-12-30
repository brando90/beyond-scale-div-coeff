"""Deterministic builder and double-blind leak scanner for tmlr_10746_anonymous_supplementary.zip.

Preserves all existing Exp 11–16 archive entries while adding Exp 17 (cross-probe/untied anatomy,
0-epoch ablation, and zero-XOR/cross-domain Fisher regimes), scrubbing any non-anonymous repository
or host URLs, normalizing ZIP timestamps/metadata, and enforcing zero author/host leaks.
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
    r"mercury[12]\.stanford",
    r"skampere[123]\.stanford",
    r"whale\.stanford",
    r"/dfs/scratch0/",
    r"/lfs/mercury",
    r"/lfs/skampere",
]
FORBIDDEN_RE = re.compile("|".join(FORBIDDEN_PATTERNS), re.IGNORECASE)


def sanitize_prereg_for_anonymous_zip(md_text: str) -> str:
    lines = []
    for line in md_text.splitlines():
        if "github.com/brando90" in line:
            continue
        line = re.sub(r"Stanford Network Analysis Project \(`mercury2`\)", "anonymous research cluster (NVIDIA RTX A4000 GPUs)", line)
        line = re.sub(r"Stanford Network Analysis Project `mercury2`", "anonymous research cluster", line)
        lines.append(line)
    return "\n".join(lines) + "\n"


def build_and_verify() -> None:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Base supplement zip missing: {ZIP_PATH}")

    # Load existing entries, dropping any stale section3_13_controls/cross_probe_ablation_and_regimes/* or test_exp17*
    kept: list[tuple[str, bytes]] = []
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for name in zf.namelist():
            if name.startswith("section3_13_controls/cross_probe_ablation_and_regimes/"):
                continue
            if name == "section3_13_controls/tests/test_exp17_cross_probe_and_regimes.py":
                continue
            kept.append((name, zf.read(name)))

    # Add Exp 17 files
    prefix = "section3_13_controls/cross_probe_ablation_and_regimes"
    prereg_anon = sanitize_prereg_for_anonymous_zip((EXP17 / "PREREG.md").read_text())
    kept.append((f"{prefix}/PREREG_ANONYMOUS.md", prereg_anon.encode("utf-8")))
    kept.append((f"{prefix}/run_exp17_gpu.py", (EXP17 / "run_exp17_gpu.py").read_bytes()))
    kept.append((f"{prefix}/analyze_and_plot_exp17.py", (EXP17 / "analyze_and_plot_exp17.py").read_bytes()))
    kept.append((
        "section3_13_controls/tests/test_exp17_cross_probe_and_regimes.py",
        (REPO / "tests" / "test_exp17_cross_probe_and_regimes.py").read_bytes(),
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
