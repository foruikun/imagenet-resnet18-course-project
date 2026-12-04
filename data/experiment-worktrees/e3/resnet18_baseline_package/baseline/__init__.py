"""Portable ImageNet baseline training package."""
import os
from pathlib import Path

os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parents[1] / 'runs' / 'hf_cache'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1] / 'runs' / 'matplotlib_cache'))
