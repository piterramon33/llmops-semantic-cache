"""The dashboard's inline script must parse: one syntax error and the browser skips all of it, so the
page loads but never shows any numbers. (A duplicate `label` declaration did exactly that.)"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

DASHBOARD = Path(__file__).resolve().parents[1] / "app" / "static" / "dashboard.html"
NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="needs Node.js to syntax-check the page script")
def test_dashboard_script_parses(tmp_path):
    scripts = re.findall(r"<script>(.*?)</script>", DASHBOARD.read_text(encoding="utf-8"), re.S)
    assert scripts, "no inline <script> found in dashboard.html"
    js = tmp_path / "dashboard.js"
    js.write_text("\n".join(scripts), encoding="utf-8")
    result = subprocess.run([NODE, "--check", str(js)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
