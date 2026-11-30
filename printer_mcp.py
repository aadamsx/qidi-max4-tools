#!/usr/bin/env python3
"""Invoke an enabled Moonraker MCP tool or a guarded QIDI printer workflow."""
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
        '  python3 printer_mcp.py box\n'
        '  python3 printer_mcp.py reload \'{"slot": 2, "temp": 220}\'\n'
        '  python3 printer_mcp.py objects\n'
        '  python3 printer_mcp.py exclude \'{"list": true}\'\n'
        '  python3 printer_mcp.py exclude \'{"target": 2}\'\n'
        '  python3 printer_mcp.py moonraker_mcp_version\n'
        '  python3 printer_mcp.py moonraker_objects_query --arguments-file /path/to/arguments.json\n'
        'Check printer state before repeating a timed-out hardware command.'
    ),
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
parser.add_argument('tool', metavar='TOOL',
                    help='Name from the MCP allowlist, or a local workflow (box, reload, objects, exclude).')
parser.add_argument('arguments', metavar='ARGUMENTS_JSON', nargs='?',
                    help='Tool arguments as a JSON object (default: {}).')
parser.add_argument('--arguments-file', type=Path, metavar='PATH',
                    help='Read arguments from a UTF-8 JSON file instead of the inline object.')
args = parser.parse_args()
if args.tool == 'box':
    if args.arguments is not None or args.arguments_file is not None:
        parser.error('box does not accept MCP arguments.')
    from qidi import main as qidi_main

    sys.exit(qidi_main(['box', '--json']))

inline_arguments = '{}' if args.arguments is None else args.arguments
try:
    arguments = json.loads(args.arguments_file.read_text(encoding='utf-8')
                           if args.arguments_file else inline_arguments)
except (ValueError, OSError) as error:
    parser.error(f'Could not read tool arguments. {error}')
if args.tool == 'objects':
    if arguments != {}:
        parser.error('objects accepts only an empty JSON object.')
    from qidi import main as qidi_main

    sys.exit(qidi_main(['objects', '--json']))
if args.tool == 'exclude':
    if not isinstance(arguments, dict) or set(arguments) - {'target', 'list'}:
        parser.error('exclude accepts only a JSON object with target or list.')
    list_only = arguments.get('list', False)
    if type(list_only) is not bool:
        parser.error('exclude expects a boolean list value.')
    command = ['exclude', '--json']
    if list_only:
        if 'target' in arguments:
            parser.error('exclude list cannot be combined with a target.')
        command.append('--list')
    else:
        target = arguments.get('target')
        if type(target) is int and target > 0:
            command.extend(('--index', str(target)))
        elif isinstance(target, str) and target.strip():
            command.append(f'--name={target}')
        else:
            parser.error('exclude expects a target name or a positive 1-based index.')
    from qidi import main as qidi_main

    sys.exit(qidi_main(command))
if args.tool == 'reload':
    if not isinstance(arguments, dict) or set(arguments) - {'slot', 'temp', 'purge'}:
        parser.error('reload accepts only a JSON object with slot, temp, and purge.')
    if ('slot' in arguments and type(arguments['slot']) is not int
            or 'temp' in arguments and type(arguments['temp']) not in (int, float)
            or 'purge' in arguments and type(arguments['purge']) is not bool):
        parser.error('reload expects a slot integer, temp number, and purge boolean.')
    from qidi import main as qidi_main

    command = ['reload']
    for field in ('slot', 'temp'):
        if field in arguments:
            command.extend((f'--{field}', str(arguments[field])))
    if arguments.get('purge'):
        command.append('--purge')
    sys.exit(qidi_main(command))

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
