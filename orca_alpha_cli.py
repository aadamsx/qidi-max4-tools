#!/opt/homebrew/opt/python@3.14/bin/python3.14
"""Run Alpha's CLI with separate settings; never uses the open GUI's data folder."""
import os
from pathlib import Path
import sys

APP = Path('/Applications/OrcaSlicer 2.5 Alpha/OrcaSlicer.app/Contents/MacOS/OrcaSlicer')
DATA = Path('/Users/aaron/Documents/QIDI Max4/config/orca-alpha-mcp-data')
if any(arg == '--datadir' or arg.startswith('--datadir=') for arg in sys.argv[1:]):
    raise SystemExit('This bridge owns --datadir; use its isolated MCP configuration folder.')
DATA.mkdir(parents=True, exist_ok=True)
os.execv(str(APP), [str(APP), '--datadir', str(DATA), *sys.argv[1:]])
