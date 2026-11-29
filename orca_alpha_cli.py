#!/opt/homebrew/opt/python@3.14/bin/python3.14
"""Run OrcaSlicer Alpha with an isolated settings directory."""
import argparse
import os
from pathlib import Path
import sys

APP = Path('/Applications/OrcaSlicer 2.5 Alpha/OrcaSlicer.app/Contents/MacOS/OrcaSlicer')
DATA = Path('/Users/aaron/Documents/QIDI Max4/config/orca-alpha-mcp-data')


def main():
    arguments = sys.argv[1:]
    if arguments in (['-h'], ['--help']):
        parser = argparse.ArgumentParser(
            usage='%(prog)s [ORCA_FLAGS ...]',
            description=__doc__,
            epilog=(
                'Examples\n'
                '  python3 orca_alpha_cli.py --orca-help\n'
                '  python3 orca_alpha_cli.py --slice 1 --outputdir /path/to/output /path/to/plate.3mf'
            ),
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        parser.add_argument('--orca-help', action='store_true',
                            help="Show the installed OrcaSlicer Alpha executable's options.")
        parser.add_argument('orca_flags', nargs='*', metavar='ORCA_FLAGS',
                            help='Arguments passed to Alpha. The wrapper sets --datadir.')
        parser.print_help()
        return
    if arguments == ['--orca-help']:
        arguments = ['--help']
    if any(arg == '--datadir' or arg.startswith('--datadir=') for arg in arguments):
        raise SystemExit('This bridge owns --datadir; use its isolated MCP configuration folder.')
    DATA.mkdir(parents=True, exist_ok=True)
    os.execv(str(APP), [str(APP), '--datadir', str(DATA), *arguments])


if __name__ == '__main__':
    main()
