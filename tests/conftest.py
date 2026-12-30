import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CI", "1")  # FraudDetector trains for two epochs under CI
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
