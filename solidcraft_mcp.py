#!/usr/bin/env python3
"""Start the installed SolidCraft app if needed, then bridge MCP to its UI."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

APP = Path('/Applications/SolidCraft.app')
PORT = 7878

def listening():
    try:
        with socket.create_connection(('127.0.0.1', PORT), timeout=0.3):
            return True
    except OSError:
        return False

if not listening():
    subprocess.run(['open', '-a', str(APP), '--args', '--control', str(PORT)],
                   check=True, stdout=sys.stderr)
    for _ in range(100):
        if listening():
            break
        time.sleep(0.2)
    else:
        sys.exit('SolidCraft control port did not open. Save any work, quit SolidCraft, '
                 'then use Start SolidCraft.command and retry.')

binary = str(APP / 'Contents/MacOS/solidcraft-cli')
os.execv(binary, [binary, 'mcp', '--connect', f'127.0.0.1:{PORT}',
                 '--allow-path', str(Path(__file__).resolve().parent.parent)])
