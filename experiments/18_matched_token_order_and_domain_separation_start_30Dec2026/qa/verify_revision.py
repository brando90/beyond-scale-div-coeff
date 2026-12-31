"""Check the 12-30-2026 revision against its recorded estimates, using Poppler.

Run at the Wave 3 commit. For the statistical replay use ../verify_numbers.py.
This check reads the committed PDFs and archive without rebuilding them.
"""

import json
from pathlib import Path
import re
import subprocess
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PAPERS = ROOT / "paper_latex"
TMLR = PAPERS / "TMLR_2026_BeyondScale"
DMLR = PAPERS / "DMLR_2026_BeyondScale"
PACKET = ROOT / "experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026"
IDENTIFIERS = re.compile(
    r"brando(?:90|9|\s+miranda)|alycia\s+lee|sudharsan\s+sundar|elyas\s+obbad|"
    r"allison\s+casasola|rylan\s+schaeffer|sanmi\s+koyejo|brandojazz|/users/|"
    r"/dfs/scratch|/lfs/|2306\.13840|github\.com/[^/]*brando|@stanford\.edu|"
    r"docs\.google\.com|\bSNAP\b|\bmercury[12]\b|\b(?:76254fb|9718ef9|0ff3786)",
    re.I,
)


def read_pdf(pdf):
    text = subprocess.check_output(["pdftotext", "-layout", pdf, "-"]).decode()
    assert "??" not in text, pdf
    assert b"Type 3" not in subprocess.check_output(["pdffonts", pdf]), pdf
    if pdf.parent == TMLR:
        assert "Anonymous authors" in text[:400]
        # Bibliographies may cite the authors in the third person.
        main = text.split("References\n")[0]
        metadata = subprocess.check_output(["pdfinfo", pdf]).decode()
        urls = subprocess.check_output(["pdfinfo", "-url", pdf]).decode()
        assert not IDENTIFIERS.search(main + metadata + urls), pdf
    return text


def check_estimates(text, summary):
    for entry in summary["primary"]:
        for value in (entry["mean"], *entry["ci95"]):
            assert f"{value:.5f}" in text, value
    for setting in ("full_5", "blocks_5", "full_0"):
        change = summary["estimates"][setting]["within_change"]
        for value in (change["mean"], *change["ci95"]):
            assert f"{value:.5f}" in text.replace("−", "-"), (setting, value)


def check_packet():
    response = (PACKET / "openreview_revision_response.md").read_text()
    assert not IDENTIFIERS.search(response)
    for phrase in ("Table 5", "Table 8", "Tables 9–10", "Table 11", "Figure 14", "Figure 15"):
        assert phrase in response, phrase
    with zipfile.ZipFile(PACKET / "tmlr_10746_anonymous_supplementary.zip") as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
        for path in archive.namelist():
            raw = archive.read(path)
            if path.endswith(".pdf"):
                raw = subprocess.check_output(["pdftotext", "-", "-"], input=raw)
            assert not IDENTIFIERS.search(path + "\n" + raw.decode(errors="ignore")), path
        assert b"ICML" not in archive.read("exp18/PREREG.md")
        for name in ("collect.py", "analyze.py", "plot.py", "verify_numbers.py",
                     "receipts.json", "distances.json", "summary.json", "quartets.csv"):
            assert archive.read("exp18/" + name) == (EXP / name).read_bytes(), name
        print(f"Checked {len(archive.namelist())} entries and the response.")


def main():
    for name in ("01_introduction.tex", "02_method.tex", "03_experiments.tex",
                 "04_related_work.tex", "05_discussion.tex", "98_acknowledgments.tex",
                 "99_appendix.tex", "dmlr_bib_refs.bib"):
        assert (TMLR / name).read_bytes() == (DMLR / name).read_bytes(), name
    summary = json.loads((EXP / "summary.json").read_text())
    for pdf in (TMLR / "main.pdf", DMLR / "00_dmlr_beyond_scale.pdf",
                PAPERS / "mega_tech_report/mega_tech_report.pdf"):
        text = read_pdf(pdf)
        check_estimates(text, summary)
        if pdf.parent == TMLR:
            for phrase in ("Table 5: Token order", "Table 8: Complete census",
                           "Table 9: Exploratory", "Table 10: Continuation of Table 9",
                           "Table 11: Accuracy", "Figure 14: Diversity coefficients",
                           "Figure 15: Distributions of pairwise batch distances"):
                assert phrase in text, phrase
            assert "Broader Impact Statement" in text.split("\f")[22]
        print(f"{pdf.name} passed ({text.count(chr(12))} pages).")
    check_packet()


if __name__ == "__main__":
    main()
