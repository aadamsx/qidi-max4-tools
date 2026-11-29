#!/usr/bin/env python3
"""Connect an MCP client to the installed SolidCraft desktop app."""
import argparse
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

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            'Example MCP server command\n'
            '  python3 solidcraft_mcp.py\n'
            'Starts SolidCraft if its local control port is closed. The QIDI workspace is '
            'the allowed file path. The MCP client communicates over stdin and stdout.'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.parse_args()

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


if __name__ == '__main__':
    main()
