"""Repo-only checks that Experiment 19 archive sanitization drops venue form text."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "experiments" / "11_tmlr_10746_revision_controls_and_audit_start_28Nov2026" / "build_anonymous_supplement.py"
PREREG = ROOT / "experiments" / "19_prospective_task2vec_selection_fresh_domain_pairs_start_31Dec2026" / "PREREG.md"

spec = importlib.util.spec_from_file_location("anon_supplement", BUILDER)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def test_exp19_prereg_sanitizer_drops_icml_form_line():
    sanitized = builder.sanitize_prereg_for_anonymous_zip(PREREG.read_text())
    sanitized = sanitized.replace("free SNAP mercury2 RTX A4000 GPUs", "free NVIDIA RTX A4000 GPUs")
    assert "ICML" not in sanitized
    assert "2027" not in sanitized
    assert "p-hacking form answer" not in sanitized
    assert "github.com/brando90" not in sanitized
    assert "SNAP" not in sanitized
    assert "mercury2" not in sanitized


def test_forbidden_scan_catches_parenthetical_icml_year():
    assert builder.FORBIDDEN_RE.search("Machine Learning (ICML) 2027 p-hacking")
    assert builder.FORBIDDEN_RE.search("ICML 2027")
