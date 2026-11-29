#!/usr/bin/env python3
"""List or call tools enabled in the local OrcaSlicer Alpha MCP configuration."""
import argparse
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import time
import tomllib

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            'Examples\n'
            '  python3 orca_alpha_mcp.py list\n'
            '  python3 orca_alpha_mcp.py orca_list_profiles\n'
            """  python3 orca_alpha_mcp.py orca_slice '{"model":"/path/to/plate.3mf","slice_plate":1}'"""
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('tool', metavar='TOOL', help='Run list to see enabled tool names and schemas.')
    parser.add_argument('arguments', metavar='ARGUMENTS_JSON', nargs='?', default='{}',
                        help='Tool arguments as a JSON object (default: {}).')
    parser.add_argument('--arguments-file', type=Path, metavar='PATH',
                        help='Read arguments from a JSON file instead of the inline object.')
    args = parser.parse_args()
    arguments = json.loads(args.arguments_file.read_text() if args.arguments_file else args.arguments)
    config = tomllib.loads((Path.home()/'.codex/config.toml').read_text())['mcp_servers']['orcaslicer_alpha']
    enabled = config['enabled_tools']
    if args.tool != 'list' and args.tool not in enabled:
        parser.error('Tool is not enabled in the orcaslicer_alpha configuration.')
    process = subprocess.Popen([config['command'], *config.get('args', [])],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=sys.stderr, text=True, bufsize=1,
                               cwd=config.get('cwd'), env=dict(os.environ, **config.get('env', {})))
    sequence = 0

    def call(method, params):
        nonlocal sequence
        sequence += 1
        process.stdin.write(json.dumps({'jsonrpc':'2.0', 'id':sequence,
                                       'method':method, 'params':params})+'\n')
        process.stdin.flush()
        deadline = time.monotonic() + float(config.get('tool_timeout_sec', 900))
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
        raise TimeoutError('MCP response timed out. Check the output folder before rerunning.')

    try:
        call('initialize', {'protocolVersion':'2025-11-25', 'capabilities':{},
                           'clientInfo':{'name':'orca-alpha-local-client', 'version':'1.0'}})
        process.stdin.write(json.dumps({'jsonrpc':'2.0', 'method':'notifications/initialized'})+'\n')
        process.stdin.flush()
        if args.tool == 'list':
            result = call('tools/list', {})
            result['tools'] = [t for t in result['tools'] if t['name'] in enabled]
        else:
            result = call('tools/call', {'name':args.tool, 'arguments':arguments})
        print(json.dumps(result, indent=2))
        if result.get('isError'):
            return 1
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=5)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
