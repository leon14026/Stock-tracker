"""The ECHO dashboard publishes live files only, and the lab page still builds."""

import json
import shutil
import subprocess

import pytest

from stocktracker import site


def test_waiting_briefing_uses_only_the_live_files():
    payload = site.live_payload()
    text = " ".join(payload["briefing"])
    assert payload["mode"] == "live"
    assert payload["status"]["signal"] == "2026-12-18"
    assert payload["schedule"]["early_closes"]["2026-12-24"] == "13:00"
    assert "America/Toronto" == payload["schedule"]["timezone"]
    assert "100,000.00" in text
    assert "probability" not in text.lower()
    assert "EXAMPLE" not in text
    assert payload["history"] == []


def test_synthetic_records_cannot_be_published(tmp_path):
    (tmp_path / "status.json").write_text(json.dumps({"synthetic": True}))
    with pytest.raises(ValueError, match="synthetic"):
        site.live_payload(tmp_path)


def test_risk_bands_are_fixed_and_separate_from_the_score():
    assert site.risk_band(0.008)["label"] == "Very low"
    assert site.risk_band(0.013)["label"] == "Low"
    assert site.risk_band(0.034)["label"] == "Very high"
    assert site.score_out_of_100(0.96) == 96
    assert "not a probability" in site.RISK_NOTE


def test_the_dashboard_does_not_embed_the_synthetic_preview(tmp_path):
    from stocktracker.config import load
    path = site.build(load(), {}, out_dir=tmp_path / "site")
    html = path.read_text()
    assert path.name == "index.html"
    assert "EXAMPLE" not in html
    assert '"mode": "live"' in html
    assert (tmp_path / "site" / "lab.html").exists()
    assert not (tmp_path / "site" / "preview.html").exists()
    preview = site.write_preview(tmp_path / "site")
    assert "Synthetic preview" in preview.read_text()
    assert "EXA.TO" in preview.read_text()


def test_chart_and_session_rules():
    subprocess.check_call(["node", "--test", "tests/test_echo_logic.js"])


@pytest.mark.skipif(not shutil.which("google-chrome"), reason="chrome is not installed")
def test_overview_fits_narrow_screens(tmp_path):
    from stocktracker.config import load
    out = tmp_path / "site"
    site.build(load(), {}, out_dir=out)
    site.write_preview(out)
    for width in (320, 375, 390, 430):
        for name in ("index.html", "preview.html"):
            url = out.joinpath(name).as_uri() + "?measure=1#/overview"
            proc = subprocess.run(
                ["timeout", "25", "google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu",
                 "--hide-scrollbars", f"--window-size={width},844", "--virtual-time-budget=4000",
                 "--timeout=12000", "--dump-dom", url],
                capture_output=True, text=True, check=False,
            )
            start = proc.stdout.find('id="layout-metrics">')
            assert start > 0, name + " " + str(width)
            blob = proc.stdout[start + len('id="layout-metrics">'):]
            metrics = json.loads(blob.split("</pre>", 1)[0])
            assert metrics["scrollWidth"] <= metrics["clientWidth"] + 1, (name, width, metrics)
            assert metrics["lastBottom"] is not None and metrics["lastBottom"] <= metrics["navTop"] + 1, (name, width, metrics)


def test_recommendations_are_settled_before_the_site_is_built():
    from stocktracker.config import ROOT
    text = (ROOT / ".github" / "workflows" / "update.yml").read_text()
    assert text.index("python -m stocktracker recommend") < text.index("python -m stocktracker build-site")
