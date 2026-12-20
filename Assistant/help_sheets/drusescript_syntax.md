# DruseScript Syntax, Variables, Error Handling & Session Commands

DruseScript is the unified command language used by both the in-app Terminal (`⌃\`` or bottom dock **Terminal** tab, detachable into its own window) and the headless `druse` CLI.

## Grammar & Lexing Rules (Critical)
1. **Statement structure**: `verb [subcommand…] [positional_args…] [key=value…]`
2. **No spaces around `=` in options**:
   - Correct: `dock scoring=drusina preset=standard`
   - Invalid: `dock scoring = drusina` (fails with syntax error!)
   - Exception: `set` assignments allow optional spaces around `=`: `set ph = 7.4` or `set ph=7.4`.
3. **Hyphenated option names**: Options always use hyphens `-`, never underscores (e.g., `smiles-col=SMILES`, `grid-spacing=0.375`, `keep-scaffold=on`, `min-freq=0.2`).
4. **Quoting**: Wrap values containing spaces, `=`, `;`, `#`, or SMILES syntax in double quotes `"…"`:
   - `ligand smiles "CC(=O)Oc1ccccc1C(=O)O" name=aspirin`
   - `echo "Docking $ligand at pH $ph"`
   - Supported escapes inside double quotes: `\"`, `\\`, `\n`, `\t`.
5. **Comments**: `#` at the start of a word begins a comment to the end of the line (`a#b` stays a single token).
6. **Multiple statements & line continuation**:
   - Separate statements with newlines or `;` (outside quotes).
   - End a line with `\` to continue a long command on the next line.
7. **Boolean values**: `on`/`off`, `true`/`false`, `yes`/`no`, `1`/`0` (prefer `on`/`off`).
8. **3D vectors**: comma-separated `x,y,z` with no spaces (e.g., `center=12.5,-3.0,40.2 size=22,22,22`).
9. **Duplicate options**: if the same `key=value` appears twice on one command, the last value wins.

## Variables & Session Controls
- `set <name> = <value>` — define a variable (letters, digits, `_`; cannot start with a digit). Substituted at runtime via `$name` or `${name}` (use `${name}_out.pdb` when followed by letters/digits/`_`).
- `unset <name>` — delete a variable (unsetting `onerror` restores default `stop`).
- `vars` — list all active variables and session settings.
- `set onerror=stop|continue` — `stop` (default) aborts a script on the first failing statement; `continue` reports the failure and proceeds to the next statement.
- `set script_dir=<path>` — base folder for resolving relative file paths (scripts automatically set this to their own directory).
- `echo [text…]` — print text with `$variable` expansion.
- `run <file.druse>` — execute a nested script (supports up to 16 nesting levels; inherits `onerror`).
- `wait <seconds>` — pause execution (`0`–`86400` s; interruptible with `Ctrl-C`).

## Discovery, Inspection & Logging Commands
- `help [topic…]` — list all 49 commands by category, or show full forms, types, ranges, defaults, and examples for a specific command or subcommand (e.g., `help dock`, `help ligand db`, `help prep repair`).
- `apropos <word…>` — case-insensitive search across all command, subcommand, argument, and option descriptions (e.g., `apropos tautomer`, `apropos charge`).
- `complete "<partial line>"` — print completion candidates with kind and summary (useful for scripting/debugging).
- `status` — concise workspace snapshot: loaded protein, preparation state, active ligand, Ligand Database count, selected pocket, docking results, lead-opt analogs, and key session settings.
- `version` — print Druse version and build number.
- `clear` — clear terminal scrollback (does not delete activity logs or command history).
- `history [count]` (default 20, max 10000) / `history clear`.
- `log level [debug|info|warn|error|none]` — show or change activity-log visibility threshold (GUI Logs panel `⇧⌘Y` or headless stderr).
- `log show [count=20] [level=…] [category=system|render|pdb|prep|dock|smiles|selection|network|molecule]` — print recent activity-log entries.
- `log file` — print path to the current session's timestamped `.log` file.

## In-App Terminal Keyboard Shortcuts
- `⌃\`` toggle Terminal · `⇧⌘Y` toggle Logs · `Tab` complete · `→` accept ghost suggestion · `⌥→` accept one word · `↑`/`↓` history · `⌃R` reverse history search · `⌃C` cancel running command · `⌘K` / `⌃L` clear scrollback.
