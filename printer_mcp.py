#!/usr/bin/env python3
"""Invoke an enabled tool in the local qidi_max4 Moonraker MCP configuration."""
import argparse
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import time
import tomllib

parser = argparse.ArgumentParser(
    description=__doc__,
    epilog=(
        'Examples\n'
        '  python3 printer_mcp.py moonraker_mcp_version\n'
        '  python3 printer_mcp.py moonraker_objects_query --arguments-file /path/to/arguments.json\n'
        'Check printer state before repeating a timed-out hardware command.'
    ),
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
parser.add_argument('tool', metavar='TOOL', help='Tool name from the configured allowlist.')
parser.add_argument('arguments', metavar='ARGUMENTS_JSON', nargs='?', default='{}',
                    help='Tool arguments as a JSON object (default: {}).')
parser.add_argument('--arguments-file', type=Path, metavar='PATH',
                    help='Read arguments from a UTF-8 JSON file instead of the inline object.')
args = parser.parse_args()
arguments = json.loads(args.arguments_file.read_text(encoding='utf-8')
                       if args.arguments_file else args.arguments)
config = tomllib.loads((Path.home()/'.codex/config.toml').read_text())['mcp_servers']['qidi_max4']
if args.tool not in config.get('enabled_tools', []):
    parser.error('Tool is not enabled in the qidi_max4 configuration.')
env = dict(os.environ, **config.get('env', {}))
process = subprocess.Popen([config['command'], *config.get('args', [])],
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           stderr=sys.stderr, text=True, bufsize=1, env=env)
sequence = 0

def call(method, params):
    global sequence
    sequence += 1
    process.stdin.write(json.dumps({'jsonrpc':'2.0', 'id':sequence,
                                   'method':method, 'params':params})+'\n')
    process.stdin.flush()
    deadline = time.monotonic() + float(config.get('tool_timeout_sec', 200))
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        while time.monotonic() < deadline:
            if not selector.select(max(0, deadline-time.monotonic())):
                break
            line = process.stdout.readline()
            if not line:
                raise RuntimeError('MCP server closed its output.')
            result = json.loads(line)
            if result.get('id') == sequence:
                if 'error' in result:
                    raise RuntimeError(result['error'])
                return result['result']
    raise TimeoutError('MCP response timed out. Do not repeat a hardware command '
                       'without checking printer state; it may still be running.')

try:
    call('initialize', {'protocolVersion':'2025-11-25', 'capabilities':{},
                       'clientInfo':{'name':'qidi-local-client', 'version':'1.0'}})
    process.stdin.write(json.dumps({'jsonrpc':'2.0', 'method':'notifications/initialized'})+'\n')
    process.stdin.flush()
    result = call('tools/call', {'name':args.tool, 'arguments':arguments})
    print(json.dumps(result, indent=2))
    if result.get('isError'):
        sys.exit(1)
finally:
    process.stdin.close()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.terminate()
        process.wait(timeout=5)
