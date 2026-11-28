# QIDI Max4 tools

Local macOS tools for preparing OrcaSlicer jobs, auditing support, and operating a Max4 through Moonraker.

- [Rendered automation guide](https://aadamsx.github.io/qidi-max4-tools/qidi-max4-automation.html)
- [Model-to-print walkthrough](https://aadamsx.github.io/qidi-max4-tools/qidi-max4-automation.html#project-initializer)
- [Standalone script arguments](https://aadamsx.github.io/qidi-max4-tools/qidi-max4-automation.html#direct-tools)
- [All 22 QIDI Moonraker tools](https://aadamsx.github.io/qidi-max4-tools/qidi-max4-automation.html#moonraker-tools)
- [All three Orca Alpha tools](https://aadamsx.github.io/qidi-max4-tools/qidi-max4-automation.html#orca-alpha-tools)

## Workspace setup

Use this checkout as the `tools/` folder in a local QIDI Max4 workspace with a sibling `projects/` directory. Keep the model, flattened presets, and recipe for each job in that directory. The tools use the local Homebrew Python and installed OrcaSlicer. Printer and Alpha bridge calls read their respective entries from `~/.codex/config.toml`.

Run from the checkout to see the CLI options. Set up the [iTerm alias](https://aadamsx.github.io/qidi-max4-tools/qidi-max4-automation.html#qidi-cli) to use the shorter command forms below.

```sh
/opt/homebrew/bin/python3 -B qidi.py --help
/opt/homebrew/bin/python3 -B qidi.py upload --help
```

## qidi commands

| Command and options | Use |
| --- | --- |
| `qidi status` | Read the printer, current job, temperatures, live overrides, and QIDI Box status. |
| `qidi ping` | Check the configured Moonraker endpoint. |
| `qidi history [--project NAME] [--limit N] [--files]` | Show print history and local runs. The default limit is 10 entries per list. |
| `qidi slice [--project NAME] [--config PATH] [--print]` | Slice and audit one plate. Supply a project or recipe path. An explicit recipe path takes priority. |
| `qidi audit [RUN_DIR] [--project NAME]` | Measure an existing slice from its G-code and Orca logs. |
| `qidi preview [RUN_DIR] [--project NAME] [--orca]` | Open the plate images in Preview, or open the saved 3MF in OrcaSlicer with the flag. |
| `qidi upload [RUN_DIR] [--project NAME] [--require-refill] [--print]` | Recheck a passing slice and verify the upload. The flags add the Box refill check and request a print start. |
| `qidi tune [--temp C] [--speed PCT] [--bed C] [--flow PCT]` | Set and verify one or more live Klipper overrides. |
| `qidi refill {on,off}` | Set and verify the QIDI Box Auto-Refill setting. |
| `qidi pause` | Pause the current print and verify the paused state. |
| `qidi resume` | Resume a paused print and verify the printing state. |
| `qidi cancel --yes --filename FILE` | Cancel the named active print after checking its exact filename. |

Supply a project or an explicit config to `slice`. Supply a run or tier directory to `audit`, `preview`, and `upload`, or use a project name to select its latest accepted tier. The [command reference](https://aadamsx.github.io/qidi-max4-tools/qidi-max4-automation.html#qidi-command-reference) has the setup and workflow examples.

## Files

| File | What it does |
| --- | --- |
| [qidi.py](qidi.py) | Unified CLI for slicing, audits, previews, verified uploads, printer status, history, QIDI Box, and job controls. |
| [init_grip_project.py](init_grip_project.py) | Import a mesh and flattened presets into a new project and write its job TOML. |
| [auto_slice.py](auto_slice.py) | Try support tiers, audit the slice, and transfer a passing attempt on request. |
| [audit_gcode.py](audit_gcode.py) | Measure unsupported overhang-wall gaps and branch warnings across the saved slice. |
| [audit_tree_support.py](audit_tree_support.py) | Audit direct backing for a named object at selected layer heights. |
| [print_max4.py](print_max4.py) | Legacy job runner and shared slicer and printer helpers. |
| [printer_mcp.py](printer_mcp.py) | Invoke one enabled tool on the configured QIDI Moonraker bridge. |
| [slice_max4.py](slice_max4.py) | Auto-arrange and slice locally with the unpacked Orca Max4 presets. |
| [orca_alpha_cli.py](orca_alpha_cli.py) | Run the Alpha CLI with a dedicated data directory. |
| [orca_alpha_mcp.py](orca_alpha_mcp.py) | Use the installed Alpha bridge for profile discovery, local slicing, and G-code analysis. |
| [solidcraft_mcp.py](solidcraft_mcp.py) | Launch or connect to the desktop SolidCraft control bridge. |
| [test_auto_slice.py](test_auto_slice.py) | Offline tests for overhang measurements, support tiers, and upload rechecks. |
| [test_init_grip_project.py](test_init_grip_project.py) | Offline tests for input discovery, overrides, TOML, and project isolation. |
| [test_qidi.py](test_qidi.py) | Offline tests for CLI parsing, job selection, history, previews, and mocked printer controls. |

## Offline tests

From the checkout, run all three suites together.

```sh
/opt/homebrew/bin/python3 -B -m unittest -v test_auto_slice test_init_grip_project test_qidi
```
