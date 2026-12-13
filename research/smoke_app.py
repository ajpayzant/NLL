"""Run every app page headless with AppTest and report exceptions."""
import glob, os, sys
from pathlib import Path
from streamlit.testing.v1 import AppTest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
bad = 0
for p in sorted((ROOT / "app" / "views").glob("*.py")):
    at = AppTest.from_file(str(p), default_timeout=300)
    at.run()
    errs = [e.value[:300] for e in at.exception]
    bad += bool(errs)
    print(f"{p.name:20s}", "OK" if not errs else errs)
sys.exit(1 if bad else 0)
