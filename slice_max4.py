#!/usr/bin/env python3
"""Slice locally using OrcaSlicer and its stock QIDI Max4 0.4 mm presets.
Does not connect to a printer or start a print. Creates a reviewable 3MF and G-code.
"""
import argparse
import json
from pathlib import Path
import subprocess

p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog=(
        "Example\n"
        "  python3 slice_max4.py /path/to/part.stl --output-dir /path/to/new-slice "
        "--bed-type 'Textured PEI Plate'"
    ),
)
p.add_argument('model', type=Path, help='STL, STEP, or 3MF model')
p.add_argument('--output-dir', type=Path, required=True,
               help='Directory for profiles, slice outputs, and logs. Use a fresh path.')
p.add_argument('--bed-type', required=True,
               choices=['Cool Plate', 'Engineering Plate', 'High Temp Plate', 'Textured PEI Plate'],
               help='Build plate surface to use for slicing')
p.add_argument('--filament', default='Generic PLA @Qidi X-Max 4 0.4 nozzle',
               help='Stock Orca filament preset name (default %(default)s)')
a = p.parse_args()
model = a.model.resolve(strict=True)
out = a.output_dir.resolve()
out.mkdir(parents=True, exist_ok=True)
app = Path('/Applications/OrcaSlicer.app/Contents')
profiles = app/'Resources/profiles'
manifest = json.loads((profiles/'Qidi.json').read_text())
paths = {item['name']:profiles/'Qidi'/item['sub_path'] for group in ('machine_list','process_list','filament_list') for item in manifest[group]}

def flatten(name, chain=()):
    if name in chain:
        raise ValueError(f'Circular profile inheritance: {chain + (name,)}')
    data = json.loads(paths[name].read_text())
    result = flatten(data['inherits'], chain+(name,)) if data.get('inherits') else {}
    result.update(data)
    result.pop('inherits', None)
    return result

configdir = out/'profiles'
configdir.mkdir(exist_ok=True)
for kind, name in [('printer','Qidi X-Max 4 0.4 nozzle'),('process','0.20mm Standard @X-Max 4'),('filament',a.filament)]:
    profile = flatten(name)
    if kind == 'printer':
        # Orca's Max4 default otherwise resets the selected bed on GUI import.
        bed_ids = {'Cool Plate':'1', 'Engineering Plate':'2',
                   'High Temp Plate':'3', 'Textured PEI Plate':'4'}
        profile.update(default_bed_type=bed_ids[a.bed_type], support_multi_bed_types='1')
    (configdir/f'{kind}.json').write_text(json.dumps(profile, indent=2)+'\n')
cmd = [str(app/'MacOS/OrcaSlicer'), '--datadir', str(out/'orca-config'),
       '--load-settings', f'{configdir}/printer.json;{configdir}/process.json',
       '--load-filaments', str(configdir/'filament.json'),
       '--curr-bed-type', a.bed_type,
       '--arrange', '1', '--slice', '0', '--outputdir', str(out),
       '--export-3mf', model.stem+'.3mf',
       '--export-settings', str(out/'effective-settings.json'), str(model)]
(out/'command.json').write_text(json.dumps(cmd, indent=2)+'\n')
run = subprocess.run(cmd, capture_output=True, text=True)
(out/'slice.log').write_text(run.stdout+'\n'+run.stderr)
if run.returncode:
    raise SystemExit(f'OrcaSlicer exited {run.returncode}. See {out / "slice.log"}')
gcodes = sorted(out.glob('plate_*.gcode'))
if not gcodes or not (out/(model.stem+'.3mf')).exists():
    raise SystemExit(f'OrcaSlicer returned without expected files. See {out / "slice.log"}')
settings=json.loads((out/'effective-settings.json').read_text())
print(json.dumps({'printer': settings.get('printer_settings_id'), 'process': settings.get('print_settings_id'), 'filament': settings.get('filament_settings_id'), 'bed_type': settings.get('curr_bed_type'), 'project': str(out/(model.stem+'.3mf')), 'gcode': [str(x) for x in gcodes]}, indent=2))
