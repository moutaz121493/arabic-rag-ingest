"""
Makes `pytest` work from the project root on any OS without installing
the package or setting PYTHONPATH. pytest imports this automatically.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for extra in (ROOT, ROOT / "tests"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
