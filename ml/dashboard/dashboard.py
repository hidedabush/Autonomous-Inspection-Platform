"""Terminal dashboard: run the nut model pipeline with a progress bar, pause / resume / stop it,
and see the calibration results when each step finishes.

Run inside WSL, from the repo root:

  source ~/venvs/aip-ml/bin/activate
  python ml/dashboard/dashboard.py                    # every step
  python ml/dashboard/dashboard.py --from train_side  # start at a later step

Keys: p pause, r resume, s stop, q quit. Pause freezes the running step where it is (SIGSTOP;
its GPU memory stays in use). Quitting or closing the terminal stops the running step.

Steps, each one's output going to a log file in the run folder
(ml/runs/patchcore-<backbone>/aip_synth_v0.2_<size>/):
  prepare      shrink the renders to the model input size (ml/training/prepare_inputs.py)
  train_top    train + export the top model (ml/training/train_anomaly.py)  -> top/train.log
  check_top    score calibration with ONNX Runtime + TensorRT FP16 (ml/export/verify_onnx.py)
  train_side   the same for the side model (shared by cameras a and b)
  check_side
  combine      per-nut verdict from all three cameras (ml/export/eval_views.py)

It only ever uses the calibration split: it has no way to open the locked tests (ADR-0002 D28).
"""

import argparse
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import termios
import time
import tty
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC_DATA = Path("data/aip_synth_v0.2")
TQDM = re.compile(
    r"^(?P<desc>[^|]*?):?\s*(?P<pct>\d+)%\|.*?\|\s*(?P<done>\d+)/(?P<total>\d+)"
    r"\s*\[(?P<elapsed>[\d:]+)<(?P<left>[\d:?]+)"
)
PREP = re.compile(r"^(?P<view>\w+): (?P<done>\d+)/(?P<total>\d+) images")
# Plain-language names for the progress bars the tools print.
STAGES = {
    "Selecting Coreset Indices": "building the model's memory of good patches",
    "Training": "reading the good training images",
    "Validation": "scoring calibration images",
    "Testing": "scoring calibration images",
}
PASS_CAUGHT, PASS_GOOD = 0.95, 0.05  # ADR-0002 D27, fresh test

BOLD, DIM, GREEN, RED, BLUE, YELLOW, RESET = (
    "\033[1m",
    "\033[2m",
    "\033[32m",
    "\033[31m",
    "\033[34m",
    "\033[33m",
    "\033[0m",
)


def build_steps(a: argparse.Namespace) -> tuple[list[dict], Path]:
    data = Path(f"{SRC_DATA}_{a.size}")
    run = Path(f"ml/runs/patchcore-{a.backbone}/{data.name}")
    py = sys.executable
    steps = [
        {
            "id": "prepare",
            "name": "Prepare images",
            "cmd": [
                py,
                "ml/training/prepare_inputs.py",
                "--src",
                str(SRC_DATA),
                "--size",
                str(a.size),
            ],
            "log": run / "prepare.log",
        }
    ]
    for view in ("top", "side"):
        onnx = run / view / "weights/onnx/model.onnx"
        steps += [
            {
                "id": f"train_{view}",
                "name": f"Train {view} model",
                "cmd": [
                    py,
                    "ml/training/train_anomaly.py",
                    "--view",
                    view,
                    "--data-root",
                    str(data),
                    "--backbone",
                    a.backbone,
                    "--image-size",
                    str(a.size),
                    "--memory-size",
                    str(a.memory_size),
                ],
                "log": run / view / "train.log",
            },
            {
                "id": f"check_{view}",
                "name": f"Check {view} (TensorRT)",
                "cmd": [
                    py,
                    "ml/export/verify_onnx.py",
                    "--data-root",
                    str(data),
                    "--view",
                    view,
                    "--onnx",
                    str(onnx),
                    "--tensorrt",
                    "--include-hidden",
                    "--scores-csv",
                    str(run / view / "scores_calibration.csv"),
                ],
                "log": run / view / "verify_calibration.log",
            },
        ]
    steps.append(
        {
            "id": "combine",
            "name": "Combine cameras per nut",
            "cmd": [
                py,
                "ml/export/eval_views.py",
                "--labels",
                str(data / "labels.csv"),
                "--split",
                "calibration",
                "--scores",
                str(run / "top/scores_calibration.csv"),
                str(run / "side/scores_calibration.csv"),
                "--out-json",
                str(run / "combined_calibration.json"),
            ],
            "log": run / "combined_calibration.log",
        }
    )
    return steps, run


def tail(path: Path, n: int = 6) -> list[str]:
    """Last n lines of a log, with progress-bar redraws (carriage returns) split out."""
    if not path.exists():
        return []
    with open(path, "rb") as fh:
        fh.seek(max(0, path.stat().st_size - 20000))
        text = fh.read().decode("utf-8", "replace")
    return [ln.rstrip() for ln in re.split(r"[\r\n]+", text) if ln.strip()][-n:]


def progress(lines: list[str]) -> dict | None:
    for ln in reversed(lines):
        m = TQDM.search(ln)
        if m:
            desc = m["desc"].strip().rstrip(".:")
            stage = next(
                (v for k, v in STAGES.items() if desc.startswith(k)), desc or "working"
            )
            return {
                "stage": stage,
                "pct": int(m["pct"]),
                "done": int(m["done"]),
                "total": int(m["total"]),
                "left": m["left"],
            }
        m = PREP.match(ln)
        if m:
            done, total = int(m["done"]), int(m["total"])
            return {
                "stage": f"shrinking {m['view']} images",
                "pct": 100 * done // total,
                "done": done,
                "total": total,
                "left": None,
            }
    return None


def gpu() -> str:
    try:
        out = (
            subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            .stdout.strip()
            .split(", ")
        )
        util, used, total, temp = (int(float(v)) for v in out)
        return f"GPU {util}% · {used / 1024:.1f}/{total / 1024:.1f} GB · {temp}°C"
    except Exception:  # noqa: BLE001 (no GPU tool: show nothing)
        return ""


def camera_result(view_dir: Path) -> str | None:
    """One line from the TensorRT block of verify_calibration.log."""
    log = view_dir / "verify_calibration.log"
    if not log.exists() or "TensorRT      AUROC" not in (
        text := log.read_text(errors="replace")
    ):
        return None
    head, rest = text.split("TensorRT      AUROC", 1)[1].split("\n", 1)
    auroc = float(re.search(r"([\d.]+)", head)[1])
    ms = float(re.search(r"latency ([\d.]+)", head)[1])
    good, caught = None, []
    for ln in rest.splitlines():
        m = re.match(r"\s+(\w+)\s+n=\s*(\d+)\s+(false alarms|detected)\s+([\d.]+)%", ln)
        if not m:
            break
        if m[1] == "good":
            good = float(m[4])
        else:
            caught.append(f"{m[1]} {float(m[4]):.0f}%")
    return (
        f"AUROC {auroc:.3f} · good wrongly failed {good:.1f}% · caught: "
        f"{', '.join(caught)} · {ms:.1f} ms/image"
    )


def mark(ok: bool) -> str:
    return f"{GREEN}✓{RESET}" if ok else f"{RED}✗{RESET}"


def nut_result(path: Path) -> str | None:
    if not path.exists():
        return None
    n = json.loads(path.read_text())["per_nut"]
    good = n["good"]["fail_rate"]
    defects = [v for k, v in n.items() if k != "good"]
    caught = sum(v["fail_rate"] * v["nuts"] for v in defects) / sum(
        v["nuts"] for v in defects
    )
    return (
        f"defective nuts caught {BOLD}{caught:.1%}{RESET} {mark(caught >= PASS_CAUGHT)} (≥95%)"
        f" · good nuts wrongly failed {BOLD}{good:.1%}{RESET} {mark(good <= PASS_GOOD)} (≤5%)"
    )


def bar(pct: int, width: int) -> str:
    full = width * pct // 100
    return "█" * full + "░" * (width - full)


def fmt(secs: float | None) -> str:
    if secs is None:
        return ""
    s = int(secs)
    return (
        f"{s // 3600}h {s % 3600 // 60:02d}m"
        if s >= 3600
        else f"{s // 60}m {s % 60:02d}s"
    )


class Runner:
    def __init__(self, steps: list[dict]) -> None:
        self.steps = steps
        self.status = {s["id"]: "waiting" for s in steps}
        self.started: dict[str, float] = {}
        self.ended: dict[str, float] = {}
        self.proc: subprocess.Popen | None = None
        self.fh = None
        self.i = 0
        self.paused = False
        self.state = "running"  # running | done | failed | stopped
        self.message = ""

    def tick(self) -> None:
        """Start the next step when the previous one has finished."""
        if self.state != "running":
            return
        if self.proc and self.proc.poll() is None:
            return
        if self.proc:
            s = self.steps[self.i]
            code = self.proc.returncode
            self.fh.close()
            self.ended[s["id"]] = time.time()
            self.proc = None
            if code != 0:
                self.status[s["id"]] = "failed"
                self.state = "failed"
                self.message = f"{s['name']} failed (exit code {code}): log {s['log']}"
                return
            self.status[s["id"]] = "done"
            self.i += 1
        if self.i >= len(self.steps):
            self.state, self.message = "done", "All steps finished."
            return
        s = self.steps[self.i]
        log = REPO / s["log"]
        log.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(log, "w")  # noqa: SIM115 (closed when the step ends)
        # Own process group, so pause/stop reach the step's worker processes too.
        self.proc = subprocess.Popen(
            s["cmd"],
            cwd=REPO,
            stdout=self.fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        self.status[s["id"]] = "running"
        self.started[s["id"]] = time.time()

    def send(self, sig: int) -> None:
        if self.proc and self.proc.poll() is None:
            os.killpg(os.getpgid(self.proc.pid), sig)

    def pause(self) -> None:
        if self.proc and not self.paused:
            self.send(signal.SIGSTOP)
            self.paused, self.message = True, "Paused. Press r to resume."

    def resume(self) -> None:
        if self.paused:
            self.send(signal.SIGCONT)
            self.paused, self.message = False, "Resumed."

    def stop(self) -> None:
        if not self.proc:
            return
        s = self.steps[self.i]
        self.send(signal.SIGCONT)  # a frozen process can't handle SIGTERM
        self.send(signal.SIGTERM)
        try:
            self.proc.wait(15)
        except subprocess.TimeoutExpired:
            self.send(signal.SIGKILL)
            self.proc.wait()
        self.fh.close()
        self.proc, self.paused = None, False
        self.status[s["id"]] = "stopped"
        self.ended[s["id"]] = time.time()
        self.state = "stopped"
        self.message = f"Stopped. Run again from here with: --from {s['id']}"


def draw(r: Runner, run: Path, header: str) -> None:
    cols = shutil.get_terminal_size((100, 30)).columns
    out = [f"{BOLD}Nut model training{RESET}  {DIM}{header}{RESET}    {gpu()}", ""]
    icons = {
        "waiting": f"{DIM}·{RESET}",
        "running": f"{BLUE}▶{RESET}",
        "done": f"{GREEN}✓{RESET}",
        "failed": f"{RED}✗{RESET}",
        "stopped": f"{RED}■{RESET}",
    }
    for s in r.steps:
        st = r.status[s["id"]]
        icon = f"{YELLOW}‖{RESET}" if st == "running" and r.paused else icons[st]
        t = fmt(
            (r.ended.get(s["id"], time.time()) - r.started[s["id"]])
            if s["id"] in r.started
            else None
        )
        out.append(f" {icon} {s['name']:<26}{DIM}{t:>9}{RESET}")
        if st == "running":
            lines = tail(REPO / s["log"])
            p = progress(lines)
            if p:
                width = max(10, min(40, cols - 50))
                left = f"  ~{p['left']} left" if p["left"] else ""
                out.append(f"     {DIM}{p['stage']}{RESET}")
                out.append(
                    f"     [{bar(p['pct'], width)}] {p['pct']:3d}%  "
                    f"{p['done']:,}/{p['total']:,}{left}"
                )
            else:
                last = lines[-1][: cols - 8] if lines else "starting..."
                out.append(f"     {DIM}{last}{RESET}")
    out += [
        "",
        f"{BOLD}Results{RESET} {DIM}(calibration set, TensorRT; pass mark counts only on the "
        + f"locked tests){RESET}",
    ]
    for view in ("top", "side"):
        res = camera_result(REPO / run / view)
        out.append(f"  {view:<5} {res or DIM + 'not checked yet' + RESET}")
    nut = nut_result(REPO / run / "combined_calibration.json")
    out.append(f"  {'nut':<5} {nut or DIM + 'after the combine step' + RESET}")
    if r.state == "failed":
        out += ["", f"{RED}{r.message}{RESET}"]
        out += [
            f"  {DIM}{ln[: cols - 4]}{RESET}"
            for ln in tail(REPO / r.steps[r.i]["log"], 8)
        ]
    elif r.message:
        out += ["", r.message]
    keys = (
        "[p] pause  [r] resume  [s] stop  [q] quit"
        if r.state == "running"
        else "[q] quit"
    )
    out += ["", f"{DIM}{keys}{RESET}"]
    sys.stdout.write("\033[H\033[J" + "\n".join(out) + "\n")
    sys.stdout.flush()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--from", dest="start", default="prepare", help="Step id to start at"
    )
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--memory-size", type=int, default=16384)
    a = ap.parse_args()

    steps, run = build_steps(a)
    ids = [s["id"] for s in steps]
    if a.start not in ids:
        raise SystemExit(f"--from must be one of: {', '.join(ids)}")
    r = Runner(steps[ids.index(a.start) :])
    header = f"{a.backbone} · {a.size} px · memory {a.memory_size:,} · {run}"

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    # Closing the terminal sends SIGHUP: stop the running step instead of leaving it orphaned.
    signal.signal(signal.SIGHUP, lambda *_: (r.stop(), sys.exit(1)))
    try:
        tty.setcbreak(fd)
        sys.stdout.write("\033[?25l")  # hide the cursor while redrawing
        while True:
            r.tick()
            draw(r, run, header)
            if select.select([sys.stdin], [], [], 1.0)[0]:
                key = sys.stdin.read(1).lower()
                if key == "p":
                    r.pause()
                elif key == "r":
                    r.resume()
                elif key == "s":
                    r.stop()
                elif key == "q":
                    if r.proc:
                        r.message = "Stop the running step and quit? y/n"
                        draw(r, run, header)
                        if sys.stdin.read(1).lower() != "y":
                            r.message = ""
                            continue
                        r.stop()
                    break
    except KeyboardInterrupt:
        r.stop()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        sys.stdout.write("\033[?25h\n")


if __name__ == "__main__":
    main()
