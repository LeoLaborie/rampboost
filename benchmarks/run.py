"""Run the benchmark: one process per model and fold, one line per fit in results/scores.csv.

    python benchmarks/run.py --jobs 8 --python-kumo ../kumo-env/bin/python

Fits already in the file are kept, so after Ctrl-C or a power cut the same command goes on. A fit
stopped for its time while others ran is run again at the end, alone.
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
from pathlib import Path

from models import MODELS

HERE = Path(__file__).resolve().parent
N_FOLDS = 4
CPU_LIMIT = 3600  # seconds of CPU time per fit, tuning and predictions included
STUCK = 4 * CPU_LIMIT  # seconds since the start: a process that waits forever uses no CPU time
# End of the reason of a fit stopped for its time while others ran. The same work takes more time
# when fits share the processor, so this line is not final: the fit runs again, alone, at the end.
NOT_FINAL = ", next to other fits"
NOT_RUN = "not run"  # the reason of the Kumo Tabular fits without --python-kumo
RESERVE = 3  # GB of memory that the benchmark leaves free for the rest of the machine
GB = 1024**3
COLUMNS = "dataset fold model version r2 rmse f1_macro auc cpu_seconds peak_gb reason".split()
STOPPED_FROM_OUTSIDE = (-signal.SIGKILL, -signal.SIGTERM)  # by Linux or a tool, to free memory
ONE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
LIBC = ctypes.CDLL(None)

# What one fit takes, roughly, from the pilot: CPU seconds for 1,000 rows and 10 columns, power of
# the rows, power of the columns; then GB of memory, plus GB per 1,000 rows, per 1,000 columns and
# per million cells. It decides the order of the fits, how many run together and the time left that
# is printed. It never changes a score.
COST = {
    "linear": (0.5, 0.2, 0.4, 0.2, 0, 0, 0.1),
    "lightgbm": (7, 0.45, 0.45, 0.2, 0, 0, 0.1),
    "xgboost": (12, 0.5, 0.4, 0.2, 0, 0, 0.1),
    "ebm": (60, 0.3, 1, 0.4, 0, 2.2, 0),
    "kumo": (35, 1.2, 0.4, 0.8, 0.04, 0, 5),
    "rampboost-compact": (12, 0.5, 0.4, 0.5, 0.05, 0, 0.1),
    "rampboost": (70, 0.8, 0.6, 0.5, 0.3, 0, 0.1),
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
        seconds, power_rows, power_columns, gb, gb_rows, gb_columns, gb_cells = COST[model]
        seconds *= rows**power_rows * (columns / 10) ** power_columns
        self.expected_seconds = min(seconds, CPU_LIMIT)
        # Kumo Tabular reads all the rows at once: with 8 GB, more wide tables could leave the count.
        self.limit_gb = 16 if model == "kumo" else 8
        cells = rows * min(columns, 500) / 1000  # Kumo Tabular reads at most 500 columns at once
        gb += gb_rows * rows + gb_columns * columns / 1000 + gb_cells * cells
        self.expected_gb = min(gb, self.limit_gb)
        self.is_alone = False  # True: no other fit runs at the same time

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
        if self.peak_gb > self.limit_gb:
            return f"more than {self.limit_gb} GB of memory"
        end = "" if self.is_alone else NOT_FINAL
        if self.cpu_seconds > CPU_LIMIT:
            return f"more than {CPU_LIMIT} s of CPU time{end}"
        if time.monotonic() - self.started > STUCK:
            return f"not finished after {STUCK} s{end}"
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
    return next((fit for fit in waiting if fit.expected_gb < room), None)


class Scores:
    """The lines of scores.csv, by dataset, fold and model."""

    def __init__(self, path):
        self.path = path
        self.rows = {tuple(row[name] for name in COLUMNS[:3]): row for row in read_rows(path)}

    def reason(self, fit):
        """Why this fit has no score. Empty if it has one, or no line yet."""
        return self.rows.get(fit.key, {}).get("reason", "")

    def add(self, key, found):
        names = dict(zip(COLUMNS[:3], key, strict=True))
        self.rows[key] = dict.fromkeys(COLUMNS, "") | names | found
        write_rows(self.path, COLUMNS, [self.rows[key] for key in sorted(self.rows)])


def run(fits, scores, jobs, logs):
    """Run the fits that have no final line. Return those the machine had no memory for."""
    waiting = [fit for fit in fits if fit.key not in scores.rows]
    waiting.sort(key=lambda fit: -fit.expected_seconds)
    alone = [fit for fit in fits if scores.reason(fit).endswith(NOT_FINAL)]  # to run at the end
    running, given_up = [], []  # running: in the order of the starts
    next_message = 0

    def set_aside(fit):
        """The machine is short of memory, which says nothing about the model: no line."""
        (given_up if fit.is_alone else alone).append(fit)

    try:
        while waiting or running or alone:
            for fit in list(running):
                ended = fit.has_ended()
                if not ended and not fit.limit_passed():
                    continue
                running.remove(fit)
                if not ended:
                    fit.stop()
                elif fit.process.returncode in STOPPED_FROM_OUTSIDE:
                    set_aside(fit)
                    continue
                scores.add(fit.key, fit.row())
                if reason := scores.reason(fit):
                    print("no score:", *fit.key, "-", reason, flush=True)
                if reason.endswith(NOT_FINAL):
                    alone.append(fit)
            if running and free_gb() < RESERVE:
                fit = running.pop()  # the last one started has the least to lose
                fit.stop()
                set_aside(fit)
            while len(running) < jobs and free_gb() > RESERVE:
                if fit := choose(waiting, running):
                    waiting.remove(fit)
                elif running:
                    break
                elif waiting:  # nothing seems to fit in the free memory: try the longest
                    fit = waiting.pop(0)
                elif alone:  # all the others are done
                    fit = alone.pop(0)
                    fit.is_alone = True
                else:
                    break
                fit.start(logs)
                running.append(fit)
            if time.time() > next_message:
                print(progress(fits, scores, waiting, running, alone, jobs), flush=True)
                next_message = time.time() + 60
            time.sleep(0.2)
    finally:
        for fit in running:
            fit.stop()
    return given_up


def progress(fits, scores, waiting, running, alone, jobs):
    """One line: what is done, what is left, and the time it should take."""
    left = {fit.key for fit in waiting + running + alone}
    done = [fit for fit in fits if fit.key in scores.rows and fit.key not in left]
    failed = sum(scores.reason(fit) != "" for fit in done)
    # The finished fits of a model correct the time expected for its next ones.
    expected, real = Counter(), Counter()
    for fit in done:
        if spent := scores.rows[fit.key]["cpu_seconds"]:
            expected[fit.model] += fit.expected_seconds
            real[fit.model] += float(spent)

    def seconds(fit):
        ratio = real[fit.model] / expected[fit.model] if expected[fit.model] else 1
        return min(CPU_LIMIT, ratio * fit.expected_seconds)

    def seconds_left(fit):
        """A fit already longer than expected counts for as much time again."""
        end = seconds(fit)
        if end <= fit.cpu_seconds:
            end = min(CPU_LIMIT, 2 * fit.cpu_seconds)
        return end - fit.cpu_seconds

    together = [seconds(fit) for fit in waiting] + [seconds_left(fit) for fit in running]
    one_by_one = sum(seconds(fit) for fit in alone)
    hours = (max([sum(together) / jobs, *together]) + one_by_one) / 3600
    return (
        f"{time.strftime('%H:%M')}  {len(done)} of {len(fits)} fits done, {failed} of them without "
        f"a score. {len(running)} running, {len(waiting)} waiting, {len(alone)} to run alone at "
        f"the end, about {hours:.1f} h left. {free_gb():.0f} GB of memory free."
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


def machine():
    cpu = next(line for line in open("/proc/cpuinfo") if line.startswith("model name"))
    return {
        "cpu": cpu.split(":")[1].strip(),
        "threads": os.cpu_count(),
        "memory_gb": round(read_gb(Path("/proc/meminfo"), "MemTotal")),
        "system": platform.platform(),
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
    """Stop now for a missing table or package, instead of filling the file with failures.

    Return what is installed in the environments of these fits.
    """
    for name in {fit.key[0] for fit in fits}:
        if not (HERE / "data" / f"{name}.tsv.gz").exists():
            sys.exit(f"The table {name} is missing. Run download.py.")
    code = "import json, models; print(json.dumps(models.installed()))"
    environments = {}
    for model, python in {fit.model: fit.python for fit in fits}.items():
        name = "kumo" if model == "kumo" else "main"
        if name not in environments:
            answer = subprocess.run(
                [python, "-c", code],
                env=os.environ | {"PYTHONPATH": str(HERE)},
                check=True,
                stdout=subprocess.PIPE,
            )
            environments[name] = json.loads(answer.stdout)
        package = MODELS[model][1]
        if package not in environments[name]["packages"]:
            sys.exit(f"{python} has no package {package}. README.md says how to install it.")
        installed = environments[name]["packages"][package]
        for row in scores.rows.values():
            if MODELS[row["model"]][1] == package and row["version"] not in ("", installed):
                sys.exit(
                    f"{scores.path} has lines of {row['model']} by {package} {row['version']}, and "
                    f"{installed} is installed. Delete these lines first."
                )
    return environments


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
            scores.add(fit.key, {"reason": NOT_RUN})
    for fit in ready:  # left out by an earlier run, without --python-kumo
        if scores.reason(fit) == NOT_RUN:
            del scores.rows[fit.key]
    environments = check_setup(ready, scores)
    path = folder / "environment.json"
    known = json.loads(path.read_text()) if path.exists() else {}  # by a run of other models
    path.write_text(json.dumps(known | machine() | environments, indent=1) + "\n")

    os.nice(19)  # the lowest priority: the machine stays usable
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
