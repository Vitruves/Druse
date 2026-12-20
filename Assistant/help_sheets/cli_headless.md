# Headless CLI (`druse`) — Arguments, Subcommands, Flag Combinations & Complex Pipelines

`druse` runs Druse headlessly (`Druse.app/Contents/MacOS/Druse --headless`) with no GUI window, executing the full Metal GPU / C++ / RDKit / OpenMM / cchem engine. Install once via `cli install` (`~/.local/bin`) and `cli completions install` (or Settings ▸ Terminal & CLI).

## Invocation Patterns & Argument Resolution
How `druse` interprets positional arguments after flags:
1. `druse` (no args, interactive TTY) → opens the `druse›` REPL with history (`~/.druse/console_history`), Ctrl-R search, and context-aware Tab completion.
2. `druse <script.druse>` → runs a script file when the first word ends in `.druse`, contains `/`, or names an existing file that is not a command.
3. `druse <verb> [subcommand…] [positional…] [key=value…]` → executes one single DruseScript statement directly from the shell (add `--help` after any command, e.g. `druse dock --help` or `druse ligand db --help`).
4. `druse -c "<stmt1>; <stmt2>; …"` (aliases `-e`, `--eval`) → executes inline multi-statement DruseScript in one session (remember: one-shot runs start from an empty session, so chain `fetch`/`load` → `prep` → `pocket` → `dock` → `export` in the same `-c` or `.druse` file!).
5. `druse -i <script.druse | -c "…" | verb …>` → runs the script/statements first, then stays in the interactive `druse›` REPL with the loaded protein, ligands, pockets, and docking results intact.
6. `… | druse` or `druse -` → reads and executes DruseScript from stdin (great for heredocs `druse <<'EOF'` or dynamically generated scripts).

## Complete CLI Flags & Sub-Arguments
| Flag | Sub-Argument / Allowed Values | Behavior & Combining Rules |
|---|---|---|
| `-c`, `-e`, `--eval` | `<source>` | Run `;`- or newline-separated statements in one session; quote carefully in zsh/bash (`'…'` to preserve `$var` for DruseScript, `"…"` if expanding shell vars). |
| `-i`, `--interactive` | *(switch)* | Combine with `<script>`, `-c`, or `<verb>` to inspect/explore interactively after automated setup. |
| `--var` | `<name>=<value>` | Predefine DruseScript `$name` before statement 1 executes. **Repeatable** (`--var pdb=1HSG --var ph=7.0 --var out=./res`). Overrides defaults inside the script only if the script does not overwrite `$name`. |
| `--cores` | `1..N` | Cap CPU threads for RDKit/TBB ligand prep, GFN2-xTB, OpenMM, and QSAR streaming for this run only (overrides Settings ▸ Performance). |
| `--log-level` | `debug\|info\|warn\|error\|none` | Mirror activity-log entries at or above this level to stderr (default from Settings, normally `warn`). Use `info` for timing/energy audits, `none` for silent pipelines. |
| `--echo` | *(switch)* | Print every statement to stderr right before executing it (essential for debugging long scripts). |
| `--completions` | `fish\|zsh\|bash` | Print the dynamic shell completion script to stdout. |
| `-V`, `--version` · `-h`, `--help` | *(switches)* | Print version/build or CLI usage. |

- **Streams**: results/tables/sequences → **stdout**; errors/warnings/progress/`--echo`/`--log-level` → **stderr** (safe to pipe stdout to `awk`/`jq`/`tee`).
- **Exit codes**: `0` success · `1` command failed · `2` usage/syntax error (nothing ran) · `130` Ctrl-C interrupt.

## Command & Subcommand Grammar (How Complex Commands Are Built)
Every DruseScript statement follows:
`verb [subcommand [sub-subcommand]] [positional_args…] [option=value…]`

Key multi-level subcommands to know:
- `prep` → `prep`, `prep clean`, `prep repair atoms`, `prep repair loops max-gap=15 refine=gpu`, `prep pack residues=incomplete|all|selection`, `prep hydrogens add|remove`, `prep protonate ph=7.4`, `prep states type=his|shifted`, `prep complex-protonate ph=7.4 cutoff=6.5`
- `ligand` → `ligand smiles`, `ligand load`, `ligand prep`, `ligand prep set|config|reset|stop`, `ligand db import|export|stats|save|load`, `ligand conformers <lig> generate count=20`, `ligand scaffold-analogs`
- `pocket` → `pocket detect method=auto|ml|geometric|ligand`, `pocket residues <res…> padding=5`, `pocket box center=x,y,z size=x,y,z grid-spacing=0.375`, `pocket box fit around=ligand padding=6`, `pocket waters show`, `pocket metals show`
- `dock` → `dock`, `dock batch ligands=prepared`, `dock set …`, `dock config [section] changed=on`, `dock template current|load|show|clear`, `dock covalent residue=A:CYS145 reaction=auto refine=on`, `dock ensemble-receptors load|models|align|list|clear`
- `refine` / `rescore` / `strain` → `refine complex mode=induced-fit top=10 solvation=obc`, `refine gfn2 top=5 solvation=alpb level=normal`, `refine openmm top=5`, `rescore drusml1|pignet2|gbwsa`
- `plif` → `plif compute reference=ligand`, `plif summary min-freq=0.2`, `plif filter A:ASP189:ionic A:SER195:hba match=all`, `plif cluster tanimoto=0.75`, `plif export out.csv`
- `qsar` → `qsar fetch chembl|wikipedia|moleculenet`, `qsar load`, `qsar train`, `qsar predict`, `qsar export`
- `export` → `export poses|pose|complex|results|protein|ligand|ligands|interactions|analogs|hits|batch|drusml1|session-log`

## Building Complex Multi-Stage CLI Commands & Automation

### 1. Inline Multi-Stage Pipeline (`-c`) with Quoting & Variables
```bash
druse --cores 8 --log-level info --echo \
  --var pdb=1HSG --var out=/tmp/1hsg_run \
  -c 'set onerror=stop
      fetch $pdb chains=A,B waters=remove
      prep ph=7.4 charges=gasteiger
      pocket detect method=ligand
      pocket box fit around=ligand padding=6 grid-spacing=0.375
      dock set scoring=drusina search=remc remc-replicas=8 seed=42
      dock preset=standard
      refine complex mode=induced-fit top=5 solvation=obc rerank=on
      rmsd reference top=5
      validity top=5
      export poses ${out}_poses.sdf top=5
      export results ${out}_results.csv
      export complex 1 ${out}_best.pdb'
```

### 2. Parameterized `.druse` Script Looped Over Multiple Targets from Bash/Zsh
Create `redock_target.druse`:
```
set onerror=stop
fetch $pdb chains=$chains waters=remove
prep ph=$ph charges=gasteiger
pocket detect method=ligand
pocket box fit around=ligand padding=6
dock scoring=$scoring preset=standard seed=42
results top=5
rmsd reference top=5
export results ${outdir}/${pdb}_${scoring}.csv
export complex 1 ${outdir}/${pdb}_${scoring}_top1.pdb
view mode=ribbon ligand-mode=ballstick side-chains=interacting scheme=ligand-focus
view surface on color=esp opacity=0.45
view background 0
view snapshot ${outdir}/${pdb}_${scoring}.png width=2400 height=1600 fit=pocket theme=light
```
Run across a target panel from your shell:
```bash
mkdir -p results
for pdb in 1HSG 3HTB 1ADD; do
  druse redock_target.druse \
    --var pdb=$pdb --var chains=A --var ph=7.4 --var scoring=drusina --var outdir=results \
    --cores 8 --log-level warn
done
```

### 3. Piping a Dynamic Heredoc Script (No Temp `.druse` File)
```bash
druse --cores 8 --echo <<'EOF'
set onerror=continue
fetch 6LU7 chains=A
prep waters=remove ph=7.4
ligand smiles "O=C(C=C)Nc1ccccc1" name=lead1 ph=7.4
pocket residues A:CYS145 A:HIS41 padding=6
dock covalent residue=A:CYS145 reaction=auto refine=on
plif compute
plif summary min-freq=0.2
export complex 1 mpro_covalent.pdb
EOF
```

### 4. Fault-Tolerant Batch Scripting (`set onerror=continue`) & Nested Scripts (`run`)
- Split reusable steps into `common_prep.druse` and call `run common_prep.druse` from higher-level scripts (relative paths resolve to each script's folder).
- Use `set onerror=continue` when batch-testing risky operations (e.g., optional `refine gfn2` or multiple ligands) so one failure is logged without aborting subsequent exports.
- Use `settings` / `settings set cores=N log-level=…` to change persistent defaults across runs.
