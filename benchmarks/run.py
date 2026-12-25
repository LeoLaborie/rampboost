"""Run the benchmark: one process per model and fold, one line per fit in results/scores.csv.

    python benchmarks/run.py --jobs 8 --python-kumo ../kumo-env/bin/python

Fits already in the file are kept, so after Ctrl-C or a power cut the same command goes on.
Linux only: it reads /proc to watch the memory and the CPU time of each fit.
"""

import argparse
import csv
import ctypes
import fcntl
import json
import os
import platform
import signal
import subprocess
import sys
import time
from collections import Counter
from importlib.metadata import distributions
from pathlib import Path

from models import MODELS

HERE = Path(__file__).resolve().parent
N_FOLDS = 4
CPU_LIMIT = 3600  # seconds of CPU time per fit, tuning and predictions included
STUCK = 4 * CPU_LIMIT  # seconds since the start: a process that waits forever uses no CPU time
RESERVE = 3  # GB of memory that the benchmark leaves free for the rest of the machine
GB = 1024**3
COLUMNS = "dataset fold model version r2 rmse f1_macro auc cpu_seconds peak_gb reason".split()
ONE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
LIBC = ctypes.CDLL(None)

# What one fit takes, roughly: CPU seconds for 1,000 rows and 10 columns, power of the rows, power
# of the columns; then GB of memory, GB per 1,000 rows, GB per 100 columns. It decides the order of
# the fits, how many run together and the time left that is printed. It never changes a score.
COST = {
    "linear": (3, 0.4, 0.5, 0.3, 0.05, 0.05),
    "lightgbm": (8, 0.5, 0.4, 0.3, 0.05, 0.05),
    "xgboost": (10, 0.5, 0.5, 0.3, 0.05, 0.05),
    "ebm": (60, 0.6, 0.7, 0.5, 0.1, 0.1),
    "kumo": (30, 1.1, 0.4, 1.0, 0.5, 0.3),
    "rampboost-compact": (20, 0.6, 0.6, 0.5, 0.1, 0.1),
    "rampboost": (120, 0.9, 0.7, 0.5, 0.2, 0.1),
}

# Small, wide, long and simulated tables: chosen to find failures and to estimate the time.
PILOT = """192_vineyard 505_tecator 588_fri_c4_1000_100 197_cpu_act 574_house_16H
    postoperative_patient_data bupa GAMETES_Epistasis_2_Way_1000atts_0.4H_EDM_1_EDM_1_1
    spambase coil2000""".split()


class Fit:
    """One model on one fold of one dataset, and the process that runs it."""

    def __init__(self, dataset, fold, model, python):
        self.key = (dataset["name"], str(fold), model)
        self.model, self.python = model, python
        rows, columns = int(dataset["rows"]) / 1000, int(dataset["columns"])
        seconds, power_rows, power_columns, gb, gb_rows, gb_columns = COST[model]
        seconds *= rows**power_rows * (columns / 10) ** power_columns
        self.expected_seconds = min(seconds, CPU_LIMIT)
        self.expected_gb = gb + gb_rows * rows + gb_columns * columns / 100
        # With 8 GB, Kumo Tabular would fail on the largest tables, which would leave the count.
        self.limit_gb = 16 if model == "kumo" else 8
        # Two fits of Kumo Tabular on more than 10,000 training rows could fill the memory.
        self.is_large_kumo = model == "kumo" and rows * (N_FOLDS - 1) / N_FOLDS > 10
        self.is_alone = False

    def start(self, logs):
        self.log = logs / f"{'-'.join(self.key)}.txt"
        with open(self.log, "w") as log:
            self.process = subprocess.Popen(
                [self.python, HERE / "models.py", *self.key],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=os.environ | ONE_THREAD,
                start_new_session=True,  # Ctrl-C reaches run.py only
                preexec_fn=protect_machine,
            )
        self.started = time.monotonic()
        self.cpu_seconds = self.peak_gb = self.current_gb = 0

    def has_ended(self):
        """Read CPU time and memory, from /proc or, once the process has ended, its totals."""
        pid, status, usage = os.wait4(self.process.pid, os.WNOHANG)
        if pid:
            self.process.returncode = os.waitstatus_to_exitcode(status)
            self.cpu_seconds = usage.ru_utime + usage.ru_stime
            self.peak_gb = usage.ru_maxrss * 1024 / GB
            return True
        folder = Path("/proc") / str(self.process.pid)
        ticks = (folder / "stat").read_text().rpartition(")")[2].split()[11:13]  # user, system
        self.cpu_seconds = sum(map(int, ticks)) / os.sysconf("SC_CLK_TCK")
        self.peak_gb = read_gb(folder / "status", "VmHWM")
        self.current_gb = read_gb(folder / "status", "VmRSS")
        return False

    def stop(self):
        self.process.kill()
        while not self.has_ended():
            time.sleep(0.05)

    def limit_passed(self):
        """Why the fit fails, or an empty text."""
        if self.cpu_seconds > CPU_LIMIT:
            return f"more than {CPU_LIMIT} s of CPU time"
        if self.peak_gb > self.limit_gb:
            return f"more than {self.limit_gb} GB of memory"
        if time.monotonic() - self.started > STUCK:
            return f"not finished after {STUCK} s"
        return ""

    def row(self):
        """The line of scores.csv. A fit has scores or a reason, never both."""
        found = {}
        for line in self.log.read_text().splitlines():
            if line.startswith("result "):
                found |= json.loads(line.removeprefix("result "))
        reason = self.limit_passed() or found.get("reason", "")
        if not reason and self.process.returncode != 0:
            reason = f"the process ended with code {self.process.returncode}"
        if reason:
            found = {"version": found.get("version", ""), "reason": reason}
        found["cpu_seconds"] = f"{self.cpu_seconds:.1f}"
        found["peak_gb"] = f"{self.peak_gb:.2f}"
        return found


def protect_machine():
    """Runs in the new process, before the fit."""
    LIBC.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: if run.py dies, the fit dies too
    Path("/proc/self/oom_score_adj").write_text("1000")  # short of memory, Linux kills it first


def read_gb(path, name):
    """A line such as "VmRSS:  1234 kB" of a file in /proc; 0 if the process has just ended."""
    lines = [line.split() for line in path.read_text().splitlines()]
    return next((int(words[1]) * 1024 / GB for words in lines if words[0] == name + ":"), 0)


def free_gb():
    return read_gb(Path("/proc/meminfo"), "MemAvailable")


def choose(waiting, running):
    """The longest fit that leaves RESERVE free once every running fit has reached its peak."""
    promised = sum(max(0, fit.expected_gb - fit.current_gb) for fit in running)
    room = free_gb() - promised - RESERVE
    large_kumo_runs = any(fit.is_large_kumo for fit in running)
    for fit in waiting:
        if fit.expected_gb < room and not (fit.is_large_kumo and large_kumo_runs):
            return fit
    return None


class Scores:
    """The lines of scores.csv, by dataset, fold and model."""

    def __init__(self, path):
        self.path = path
        self.rows = {tuple(row[name] for name in COLUMNS[:3]): row for row in read_rows(path)}

    def add(self, key, found):
        names = dict(zip(COLUMNS[:3], key, strict=True))
        self.rows[key] = dict.fromkeys(COLUMNS, "") | names | found
        write_rows(self.path, COLUMNS, [self.rows[key] for key in sorted(self.rows)])


def run(fits, scores, jobs, logs):
    """Run the fits that have no line yet. Return those the machine had no memory for."""
    waiting = [fit for fit in fits if fit.key not in scores.rows]
    waiting.sort(key=lambda fit: -fit.expected_seconds)
    running, stopped, given_up = [], [], []  # running: in the order of the starts
    next_message = 0

    def set_aside(fit):
        """The machine is short of memory, which says nothing about the model: no line."""
        (given_up if fit.is_alone else stopped).append(fit)

    try:
        while waiting or running or stopped:
            for fit in list(running):
                ended = fit.has_ended()
                if not ended and not fit.limit_passed():
                    continue
                running.remove(fit)
                if not ended:
                    fit.stop()
                elif fit.process.returncode == -signal.SIGKILL:  # by Linux, to free memory
                    set_aside(fit)
                    continue
                scores.add(fit.key, fit.row())
                if reason := scores.rows[fit.key]["reason"]:
                    print("no score:", *fit.key, "-", reason, flush=True)
            if running and free_gb() < RESERVE:
                fit = running.pop()  # the last one started has the least to lose
                fit.stop()
                set_aside(fit)
            while len(running) < jobs and free_gb() > RESERVE:
                fit = choose(waiting, running)
                if not fit and not running:  # nothing seems to fit: try one with nothing else
                    fit = (waiting + stopped + [None])[0]
                if not fit:
                    break
                if fit in waiting:
                    waiting.remove(fit)
                else:  # only once all the others are done
                    stopped.remove(fit)
                    fit.is_alone = True
                fit.start(logs)
                running.append(fit)
            if time.time() > next_message:
                print(progress(fits, scores.rows, waiting + stopped, running, jobs), flush=True)
                next_message = time.time() + 60
            time.sleep(0.5)
    finally:
        for fit in running:
            fit.stop()
    return given_up


def progress(fits, rows, waiting, running, jobs):
    """One line: what is done, what is left, and the time it should take."""
    done = [fit for fit in fits if fit.key in rows]
    failed = sum(rows[fit.key]["reason"] != "" for fit in done)
    # The finished fits of a model correct the time expected for its next ones.
    expected, real = Counter(), Counter()
    for fit in done:
        if rows[fit.key]["cpu_seconds"]:
            expected[fit.model] += fit.expected_seconds
            real[fit.model] += float(rows[fit.key]["cpu_seconds"])

    def seconds(fit):
        ratio = real[fit.model] / expected[fit.model] if expected[fit.model] else 1
        return min(CPU_LIMIT, ratio * fit.expected_seconds)

    left = [seconds(fit) for fit in waiting] + [
        max(0, seconds(fit) - fit.cpu_seconds) for fit in running
    ]
    in_a_row = sum(seconds(fit) for fit in waiting if fit.is_large_kumo)
    hours = max(sum(left) / jobs, in_a_row) / 3600
    return (
        f"{time.strftime('%H:%M')}  {len(done)} of {len(fits)} fits done, {failed} of them without "
        f"a score. {len(running)} running, {len(waiting)} waiting, about {hours:.1f} h left. "
        f"{free_gb():.0f} GB of memory free."
    )


def read_rows(path):
    if not path.exists():
        return []
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def write_rows(path, columns, rows):
    """Replace the file in one step: after a power cut, it is the old one or the new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with open(temporary, "w", newline="") as file:
        writer = csv.DictWriter(file, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def environment():
    """The machine and the versions of this environment, for environment.json."""
    cpu = next(line for line in open("/proc/cpuinfo") if line.startswith("model name"))
    return {
        "cpu": cpu.split(":")[1].strip(),
        "threads": os.cpu_count(),
        "memory_gb": round(read_gb(Path("/proc/meminfo"), "MemTotal")),
        "system": platform.platform(),
        "python": platform.python_version(),
        "packages": dict(sorted((package.name, package.version) for package in distributions())),
    }


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    names = ", ".join(COST)
    parser.add_argument("--models", nargs="+", choices=COST, metavar="MODEL", help=names)
    parser.add_argument("--datasets", nargs="+", metavar="DATASET", help="default: all of them")
    parser.add_argument("--jobs", type=int, default=4, help="fits at once, 4 by default")
    parser.add_argument(
        "--pilot", action="store_true", help="fold 0 of ten datasets, written to runs/pilot/"
    )
    parser.add_argument(
        "--python-kumo", help="Python with requirements-kumo.txt; without it, kumo is not run"
    )
    return parser.parse_args()


def check_setup(fits, scores):
    """Stop now for a missing table or package, instead of filling the file with failures."""
    for name in {fit.key[0] for fit in fits}:
        if not (HERE / "data" / f"{name}.tsv.gz").exists():
            sys.exit(f"The table {name} is missing. Run download.py.")
    for model, python in {(fit.model, fit.python) for fit in fits}:
        code = f"import importlib.metadata as m; print(m.version('{MODELS[model][1]}'))"
        installed = subprocess.run([python, "-c", code], check=True, stdout=subprocess.PIPE)
        found = {row["version"] for key, row in scores.rows.items() if key[2] == model}
        if found - {"", installed.stdout.decode().strip()}:
            sys.exit(f"{scores.path} has lines of {model} by another version. Delete them first.")


def lock(folder):
    """Two run.py on the same file would erase each other's lines."""
    handle = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"Another run.py is writing to {folder}.")


def main():
    arguments = parse_arguments()
    datasets = {row["name"]: row for row in read_rows(HERE / "datasets.csv")}
    names = arguments.datasets or (PILOT if arguments.pilot else list(datasets))
    folds = range(1 if arguments.pilot else N_FOLDS)
    pythons = dict.fromkeys(COST, sys.executable) | {"kumo": arguments.python_kumo}
    fits = [
        Fit(datasets[name], fold, model, pythons[model])
        for name in names
        for fold in folds
        for model in arguments.models or COST
    ]
    folder = HERE / ("runs/pilot" if arguments.pilot else "results")
    logs = HERE / ("runs/pilot/logs" if arguments.pilot else "runs/logs")
    folder.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    lock(folder)

    scores = Scores(folder / "scores.csv")
    skipped = [fit for fit in fits if not fit.python]
    ready = [fit for fit in fits if fit.python]
    for fit in skipped:
        if fit.key not in scores.rows:
            scores.add(fit.key, {"reason": "not run"})
    for fit in ready:  # left out by an earlier run, without --python-kumo
        if scores.rows.get(fit.key, {}).get("reason") == "not run":
            del scores.rows[fit.key]
    check_setup(ready, scores)
    (folder / "environment.json").write_text(json.dumps(environment(), indent=1) + "\n")

    os.nice(19)  # every other program goes first
    try:
        given_up = run(ready, scores, arguments.jobs, logs)
    except KeyboardInterrupt:
        sys.exit("Stopped. Every finished fit is saved, the same command goes on from here.")
    if given_up:
        names = ", ".join(" ".join(fit.key) for fit in given_up)
        sys.exit(f"Not enough free memory for: {names}. Run the same command again later.")
    print(f"All {len(fits)} fits have a line in {scores.path}.")


if __name__ == "__main__":
    main()
