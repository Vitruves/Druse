#!/usr/bin/env python3
"""
Quiet single-line progress bar wrapper for Druse's Makefile build steps.

Runs an arbitrary build command (cmake, xcodegen, xcodebuild, bundle_dmg.sh),
captures all noisy output to a log file, and renders a live single-line
progress bar with a short human-readable status message on stderr.
On failure, prints the relevant error lines and points to the full log.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

# ANSI colors (enabled only on TTY)
GREEN = "\033[32m"
RED = "\033[31m"
CYAN = "\033[36m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"

# Regexes to parse CMake, XcodeGen, xcodebuild, and bundle_dmg.sh output
RE_CMAKE_PCT = re.compile(r"^\s*\[\s*(\d+)%\]\s*(.+)")
RE_CMAKE_BUILDING = re.compile(r"Building\s+(?:CXX|C|OBJCXX|OBJC)\s+object\s+.+/([^/\s]+?)(?:\.o)?$")
RE_CMAKE_LINKING = re.compile(r"Linking\s+(?:CXX|C)\s+(?:static|shared)?\s*(?:library|executable)\s+(.+)")
RE_CMAKE_OPENMM = re.compile(r"(?:openmm|OpenMM|xtb|tblite|mctc|gemmi|rdkit)", re.IGNORECASE)

RE_XCODE_METAL = re.compile(r"(?:CompileMetalFile|MetalLink)\b.*?([A-Za-z0-9_+.-]+\.(?:metal|air|metallib))")
RE_XCODE_SWIFT_FILE = re.compile(r"SwiftCompile\s+\S+\s+\S+\s+(?:Compiling\\\s+)?.*?/([A-Za-z0-9_+.-]+\.swift)")
RE_XCODE_SWIFT_COMPILE = re.compile(r"(?:CompileSwift|SwiftEmitModule|SwiftDriver)\b")
RE_XCODE_CC_FILE = re.compile(r"(?:CompileC|CompileCXX)\b.*?/([A-Za-z0-9_+.-]+\.(?:c|cc|cpp|m|mm))")
RE_XCODE_LINK = re.compile(r"^\s*Ld\s+.*?/([^/\s]+)\s+")
RE_XCODE_CODESIGN = re.compile(r"^\s*(?:CodeSign|SignManual|Validate|Touch)\b")
RE_XCODE_COPY = re.compile(r"^\s*(?:CpResource|CopySwiftLibs|CopyStringsFile|CompileAssetCatalog|CompileMLModel|ProcessInfoPlistFile|PBXCp)\b")
RE_XCODE_PKG = re.compile(r"(?:Resolve Package Graph|Fetching from|Computing version for|Resolved source packages|Planning build)")

RE_DMG_STEP = re.compile(r"^==>\s*(.+)")
RE_ERROR_LINE = re.compile(
    r"(?:\berror:|fatal error:|BUILD FAILED|CMake Error|ld: symbol\(s\) not found|Undefined symbols|xcodegen.*Error|ERROR:)",
    re.IGNORECASE,
)


def fmt_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    m, s = divmod(total, 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"


class ProgressTracker:
    def __init__(
        self,
        phase: str,
        start_pct: float,
        end_pct: float,
        initial_status: str,
        start_time: float,
        is_tty: bool,
    ) -> None:
        self.phase = phase
        self.start_pct = start_pct
        self.end_pct = end_pct
        self.progress = start_pct
        self.status = initial_status
        self.start_time = start_time
        self.is_tty = is_tty
        self.lock = threading.Lock()
        self.frame_idx = 0
        self.last_logged_status = ""
        # Phase-internal counters for smooth asymptotic progress
        self.xcode_stage = 0  # 0=plan, 1=metal, 2=compile, 3=resources, 4=link, 5=sign
        self.compile_units = 0
        self.metal_units = 0

    def _set_local(self, fraction: float, status: str | None = None) -> None:
        fraction = max(0.0, min(0.99, fraction))
        target = self.start_pct + (self.end_pct - self.start_pct) * fraction
        with self.lock:
            if target > self.progress:
                self.progress = target
            if status:
                self.status = status

    def creep(self) -> None:
        """Gently advance progress while a long compilation/link step is quiet."""
        with self.lock:
            ceiling = self.start_pct + (self.end_pct - self.start_pct) * 0.96
            if self.progress < ceiling:
                remaining = ceiling - self.progress
                self.progress += min(0.18, remaining * 0.012)

    def feed_line(self, raw_line: str) -> None:
        line = raw_line.strip()
        if not line:
            return

        if self.phase == "cmake":
            if "Check for working" in line or "Detecting" in line:
                self._set_local(0.35, "Checking C++ toolchain...")
            elif "Found " in line:
                self._set_local(0.65, "Locating RDKit, Eigen & Boost...")
            elif "Configuring done" in line:
                self._set_local(0.85, "Generating CMake build files...")
            elif "Generating done" in line:
                self._set_local(0.95, "C++ core configured")
            return

        if self.phase == "core":
            m_pct = RE_CMAKE_PCT.match(line)
            if m_pct:
                pct = int(m_pct.group(1)) / 100.0
                rest = m_pct.group(2)
                m_bld = RE_CMAKE_BUILDING.search(rest)
                m_lnk = RE_CMAKE_LINKING.search(rest)
                if m_bld:
                    self._set_local(pct, f"Compiling C++ core ({m_bld.group(1)})...")
                elif m_lnk:
                    target = os.path.basename(m_lnk.group(1).strip())
                    self._set_local(pct, f"Linking {target}...")
                else:
                    short = rest[:48]
                    self._set_local(pct, f"Building C++ core ({short})...")
            elif RE_CMAKE_OPENMM.search(line) and ("Building" in line or "Performing" in line):
                self._set_local(0.45, "Building native chemistry libraries...")
            return

        if self.phase == "project":
            if "Generating project" in line:
                self._set_local(0.6, "Generating Xcode project...")
            elif "Writing project" in line or "Created project" in line:
                self._set_local(0.95, "Xcode project ready")
            elif "Cache" in line or "Skipping" in line:
                self._set_local(0.95, "Xcode project up to date")
            return

        if self.phase == "app":
            if RE_XCODE_PKG.search(line):
                self.xcode_stage = max(self.xcode_stage, 0)
                self._set_local(0.06, "Resolving Swift packages & build plan...")
                return

            m_metal = RE_XCODE_METAL.search(line)
            if m_metal:
                self.xcode_stage = max(self.xcode_stage, 1)
                self.metal_units += 1
                frac = 0.08 + 0.14 * (1.0 - 1.0 / (1.0 + self.metal_units / 6.0))
                self._set_local(frac, f"Compiling Metal shaders ({m_metal.group(1)})...")
                return

            m_swift = RE_XCODE_SWIFT_FILE.search(line)
            if m_swift:
                self.xcode_stage = max(self.xcode_stage, 2)
                self.compile_units += 1
                frac = 0.22 + 0.62 * (1.0 - 1.0 / (1.0 + self.compile_units / 35.0))
                self._set_local(frac, f"Compiling Swift ({m_swift.group(1)})...")
                return

            m_cc = RE_XCODE_CC_FILE.search(line)
            if m_cc:
                self.xcode_stage = max(self.xcode_stage, 2)
                self.compile_units += 1
                frac = 0.22 + 0.62 * (1.0 - 1.0 / (1.0 + self.compile_units / 35.0))
                self._set_local(frac, f"Compiling native sources ({m_cc.group(1)})...")
                return

            if RE_XCODE_SWIFT_COMPILE.search(line) and self.xcode_stage <= 2:
                self.xcode_stage = max(self.xcode_stage, 2)
                self.compile_units += 1
                frac = 0.22 + 0.62 * (1.0 - 1.0 / (1.0 + self.compile_units / 35.0))
                self._set_local(frac, "Compiling Swift modules...")
                return

            if RE_XCODE_COPY.search(line):
                self.xcode_stage = max(self.xcode_stage, 3)
                self._set_local(0.86, "Copying resources & ML models...")
                return

            m_ld = RE_XCODE_LINK.match(line)
            if m_ld:
                self.xcode_stage = max(self.xcode_stage, 4)
                binary = m_ld.group(1)
                self._set_local(0.92, f"Linking {binary}...")
                return

            if RE_XCODE_CODESIGN.match(line):
                self.xcode_stage = max(self.xcode_stage, 5)
                self._set_local(0.97, "Signing Druse.app...")
                return

            if "BUILD SUCCEEDED" in line:
                self._set_local(0.99, "Finalizing build...")
            return

        if self.phase == "dmg":
            m_dmg = RE_DMG_STEP.match(line)
            if m_dmg:
                msg = m_dmg.group(1).strip()
                lower = msg.lower()
                if "resource" in lower:
                    self._set_local(0.15, "Checking bundled resources...")
                elif "dylib" in lower or "framework" in lower or "dependenc" in lower:
                    self._set_local(0.45, "Bundling dynamic libraries...")
                elif "sign" in lower:
                    self._set_local(0.70, "Signing portable bundle...")
                elif "dmg" in lower or "disk image" in lower or "hdiutil" in lower:
                    self._set_local(0.85, "Creating DMG disk image...")
                elif "notar" in lower:
                    self._set_local(0.93, "Notarizing DMG...")
                else:
                    self._set_local(0.5, msg[:52])
            return

    def render(self, final: bool = False, failed: bool = False, done_message: str | None = None) -> None:
        with self.lock:
            pct = 100.0 if final else self.progress
            status = (done_message or self.status) if (final or failed) else self.status
            elapsed = fmt_elapsed(time.monotonic() - self.start_time)
            spinner = SPINNER_FRAMES[self.frame_idx % len(SPINNER_FRAMES)]
            self.frame_idx += 1

        if not self.is_tty:
            if final:
                sys.stderr.write(f"[100%] {status} ({elapsed})\n")
                sys.stderr.flush()
            elif failed:
                sys.stderr.write(f"[FAIL] {status} ({elapsed})\n")
                sys.stderr.flush()
            elif status != self.last_logged_status:
                self.last_logged_status = status
                sys.stderr.write(f"[{int(pct):3d}%] {status}\n")
                sys.stderr.flush()
            return

        cols = shutil.get_terminal_size((100, 24)).columns
        bar_width = 24 if cols >= 80 else 16
        filled = int(round(bar_width * max(0.0, min(100.0, pct)) / 100.0))
        bar = "█" * filled + "░" * (bar_width - filled)

        if failed:
            prefix_plain = f"✗ [{bar}] {int(pct):3d}%  "
            prefix = f"{RED}✗{RESET} [{RED}{bar}{RESET}] {int(pct):3d}%  "
        elif final:
            prefix_plain = f"✓ [{bar}] 100%  "
            prefix = f"{GREEN}✓{RESET} [{GREEN}{bar}{RESET}] {BOLD}100%{RESET}  "
        else:
            prefix_plain = f"{spinner} [{bar}] {int(pct):3d}%  "
            prefix = f"{CYAN}{spinner}{RESET} [{CYAN}{bar}{RESET}] {int(pct):3d}%  "

        suffix_plain = f" ({elapsed})"
        suffix = f" {DIM}({elapsed}){RESET}"

        max_status = max(12, cols - len(prefix_plain) - len(suffix_plain) - 1)
        if len(status) > max_status:
            status = status[: max_status - 1] + "…"

        line = f"\r\033[2K{prefix}{status}{suffix}"
        if final or failed:
            line += "\n"
        sys.stderr.write(line)
        sys.stderr.flush()


def resolve_session(timer_file: Path | None, reset: bool) -> tuple[float, bool]:
    """Return (monotonic_start_time, is_new_session)."""
    now = time.monotonic()
    wall = time.time()
    if timer_file is None:
        return now, True
    timer_file.parent.mkdir(parents=True, exist_ok=True)
    if not reset and timer_file.exists():
        try:
            saved_wall = float(timer_file.read_text().strip())
            delta = max(0.0, wall - saved_wall)
            # Continue an active multi-step make session (ignore stale files > 30 min)
            if delta < 1800:
                return now - delta, False
        except ValueError:
            pass
    try:
        timer_file.write_text(f"{wall:.6f}\n")
    except OSError:
        pass
    return now, True


def extract_error_excerpt(lines: list[str], limit: int = 35) -> list[str]:
    matched_indices = [i for i, l in enumerate(lines) if RE_ERROR_LINE.search(l)]
    if not matched_indices:
        return lines[-limit:]
    selected: list[str] = []
    seen: set[int] = set()
    for idx in matched_indices:
        for j in range(max(0, idx - 1), min(len(lines), idx + 3)):
            if j not in seen:
                seen.add(j)
                selected.append(lines[j])
        if len(selected) >= limit:
            break
    return selected[:limit]


def main() -> int:
    parser = argparse.ArgumentParser(description="Single-line progress bar wrapper for build commands.")
    parser.add_argument("--phase", required=True, choices=("cmake", "core", "project", "app", "dmg"))
    parser.add_argument("--range", dest="pct_range", default="0:100", help="Start:end percent span (e.g. 30:100)")
    parser.add_argument("--label", required=True, help="Initial status phrase")
    parser.add_argument("--done-label", default=None, help="Final status phrase when --finish is set")
    parser.add_argument("--finish", action="store_true", help="Complete bar at 100%% with newline")
    parser.add_argument("--log", default="build/build.log", help="Path to write full raw build log")
    parser.add_argument("--reset-log", action="store_true", help="Truncate log file before running")
    parser.add_argument("--timer-file", default="build/.build_start", help="Shared elapsed timer file across steps")
    parser.add_argument("--reset-timer", action="store_true", help="Reset elapsed timer at start of step")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (after --)")
    args = parser.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("Missing command after --")

    try:
        start_s, end_s = args.pct_range.split(":", 1)
        start_pct, end_pct = float(start_s), float(end_s)
    except ValueError:
        parser.error(f"Invalid --range '{args.pct_range}', expected START:END")

    is_tty = sys.stderr.isatty()
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timer_path = Path(args.timer_file) if args.timer_file else None
    start_time, is_new_session = resolve_session(timer_path, args.reset_timer)

    tracker = ProgressTracker(
        phase=args.phase,
        start_pct=start_pct,
        end_pct=end_pct,
        initial_status=args.label,
        start_time=start_time,
        is_tty=is_tty,
    )

    captured_lines: list[str] = []
    stop_event = threading.Event()
    proc: subprocess.Popen[str] | None = None
    interrupted = False

    def handle_sigint(_signum: int, _frame: object) -> None:
        nonlocal interrupted
        interrupted = True
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGINT)
            except OSError:
                pass

    signal.signal(signal.SIGINT, handle_sigint)

    def ticker() -> None:
        while not stop_event.wait(0.15):
            tracker.creep()
            tracker.render()

    log_mode = "w" if (args.reset_log or is_new_session) else "a"
    tracker.render()
    tick_thread = threading.Thread(target=ticker, daemon=True)
    tick_thread.start()

    try:
        with log_path.open(log_mode, encoding="utf-8", errors="replace") as log_file:
            log_file.write(f"\n===== [{args.phase}] {' '.join(cmd)} =====\n")
            log_file.flush()

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                log_file.write(raw_line)
                clean = raw_line.rstrip("\r\n")
                captured_lines.append(clean)
                if len(captured_lines) > 4000:
                    del captured_lines[:1000]
                tracker.feed_line(clean)

            returncode = proc.wait()
    finally:
        stop_event.set()
        tick_thread.join(timeout=0.5)

    if interrupted:
        tracker.render(failed=True, done_message="Build cancelled")
        if timer_path and timer_path.exists():
            timer_path.unlink(missing_ok=True)
        return 130

    if returncode != 0:
        tracker.render(failed=True, done_message=f"Failed: {args.label}")
        if timer_path and timer_path.exists():
            timer_path.unlink(missing_ok=True)
        excerpt = extract_error_excerpt(captured_lines)
        if excerpt:
            sys.stderr.write("\n")
            for line in excerpt:
                sys.stderr.write(f"  {line}\n")
        sys.stderr.write(f"\nFull build log: {log_path}\n")
        sys.stderr.flush()
        return returncode

    if args.finish:
        tracker.render(final=True, done_message=args.done_label or "Build complete")
        if timer_path and timer_path.exists():
            timer_path.unlink(missing_ok=True)
    else:
        # Advance smoothly to end of this phase without printing a newline
        with tracker.lock:
            tracker.progress = max(tracker.progress, end_pct)
        tracker.render()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
