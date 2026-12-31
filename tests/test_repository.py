"""
Automated Portfolio Verification Test Suite (Pytest)
====================================================
Verifies that:
1. Core datasets load cleanly without missing values.
2. Every core Regression, Classification, Boosting, Validation, and NLP script
   executes without errors (with Matplotlib in non-interactive Agg mode).
3. Optional XGBoost/LightGBM scripts and missing-CSV preserved scripts handle
   unavailable external dependencies/files gracefully with exit code 0.
4. Internal Markdown links across all README files point to existing local paths.
5. Both Power BI .pbix files exist and are non-empty.
"""

from pathlib import Path
import re
import runpy
import urllib.parse

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SPYDER_ROOT = REPO_ROOT / "Spyder"


def _collect_all_python_scripts() -> list[Path]:
    return sorted(SPYDER_ROOT.rglob("*.py"))


def test_india_crime_dataset_integrity():
    csv_path = REPO_ROOT / "datasets" / "india_crime_data_2014_2023.csv"
    assert csv_path.exists(), "Recovered India crime dataset is missing"
    df = pd.read_csv(csv_path)
    assert df.shape == (18, 9)
    assert int(df.isnull().sum().sum()) == 0
    assert set(df["Year"].unique()) == {2014, 2023}


def test_powerbi_files_preserved():
    tata = REPO_ROOT / "PowerBI" / "TATA.pbix"
    airtel = REPO_ROOT / "PowerBI" / "airtell.pbix"
    assert tata.exists() and tata.stat().st_size > 100_000
    assert airtel.exists() and airtel.stat().st_size > 100_000


@pytest.mark.parametrize(
    "script_path",
    _collect_all_python_scripts(),
    ids=lambda p: p.relative_to(SPYDER_ROOT).as_posix(),
)
def test_spyder_script_runs_cleanly(script_path: Path, monkeypatch):
    """Execute each script independently from its own folder (matching Spyder F5)."""
    monkeypatch.chdir(script_path.parent)
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    try:
        try:
            runpy.run_path(str(script_path), run_name="__main__")
        except SystemExit as exc:
            assert exc.code in (0, None), f"Script exited with non-zero code {exc.code}: {script_path}"
    finally:
        plt.close("all")


def test_optional_boosting_scripts_report_install_instructions(capsys, monkeypatch):
    """Verify optional XGBoost/LightGBM scripts exit cleanly with install hints when uninstalled."""
    optional_scripts = [
        (SPYDER_ROOT / "Regression/XGBoost Regression (Optional)/xgboost_regression.py", "xgboost"),
        (SPYDER_ROOT / "Regression/LightGBM Regression (Optional)/lightgbm_regression.py", "lightgbm"),
        (SPYDER_ROOT / "Classification/XGBoost Classification (Optional)/xgboost_classification.py", "xgboost"),
        (SPYDER_ROOT / "Classification/LightGBM Classification (Optional)/lightgbm_classification.py", "lightgbm"),
        (SPYDER_ROOT / "Boosting/xgboost_student_pass.py", "xgboost"),
    ]
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)

    for script_path, pkg_name in optional_scripts:
        monkeypatch.chdir(script_path.parent)
        try:
            runpy.run_path(str(script_path), run_name="__main__")
        except SystemExit as exc:
            assert exc.code in (0, None)
            captured = capsys.readouterr()
            assert f"pip install {pkg_name}" in captured.out
            assert captured.err == ""
        finally:
            plt.close("all")


def test_all_markdown_relative_links_exist():
    """Ensure no README contains broken local relative links."""
    link_pattern = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    broken_links = []

    for md_file in sorted(REPO_ROOT.rglob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        for raw_target in link_pattern.findall(content):
            if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_no_anchor = raw_target.split("#", 1)[0]
            if not target_no_anchor:
                continue
            decoded = urllib.parse.unquote(target_no_anchor)
            resolved = (md_file.parent / decoded).resolve()
            if not resolved.exists():
                broken_links.append(f"{md_file.relative_to(REPO_ROOT)} -> {raw_target}")

    assert not broken_links, "Broken Markdown links found:\n" + "\n".join(broken_links)
