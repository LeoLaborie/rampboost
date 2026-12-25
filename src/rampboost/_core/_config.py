import math
from dataclasses import dataclass, field

import numpy as np

MAX_RULES = 100
DEPTHS = (1, 2, 3)
MAX_COND = 3
EXT_RULES = 200
EXT_TRIGGER = 0.8
EXT_TOL = 0.02
EXT_WIN = 0.7
EXT_DEPTH_ADD = 1
EXT_DEPTH_MAX = 4
LEV_MAX = 0.9
LEV_POWER = -1.0
EXTRAP_MIN = 0.1
EXTRAP_REPS = 2
PRESS_STEP = 1.25
TRANSFER_MAX_N = 3000
BIG_REG_ROWS = TRANSFER_MAX_N
CERT_KAPPA = 40.0
CERT_DRIFT = 1e-08
CERT_KMIN = 32
CERT_FAIL = 0.35
P_FINE = np.array([0.03, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97])
SPANS = (1, 2, 4)
P_COARSE = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
MIN_MISSING = 5
BEAM = 10
BEAM_CAP = 2
CANDIDATES_SCAN = 500
DEPTH_PEN = 0.02
DEPTH_CHI2 = 2.0 * math.log(BEAM)
NOVELTY_MIN = 0.02
MIN_COV_FRAC = 0.02
MIN_COV_ABS = 5.0
ALPHA_GEN = 0.005
ALPHA_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
WEAK_N = 3
WEAK_K = 10
CV_FOLDS = 5
CV_REPEATS = 2
REPEAT_ROWS = 10000
BIG_ROWS = 10000
HOLD_ROWS = 8000
FOLD_MIN = 3
SELECT_TOL = 0.01
PEN0 = 1e-06
MAX_NEWTON = 50
KLR_ITER = 300
KLR_TOL = 1e-12
KLR_FLOOR = 1e-08
KLR_SLOW = 0.5
PRIMAL_RATIO = 0.5
S4_PRIMAL = 1.0
PATH_ITER = 200
PATH_TOL = 1e-18
PATH_SLOW = 0.01
PATHS_SLOW = 0.1
FAST_TOL = 1e-13
FAST_SAFE = 3.0
LOOSE_TOL = 1e-07
FAST_SLOW = 0.1
REFINE_ROUNDS = 6
S4_SAFE = 3.0
S4_SLOW = 0.5
S4_SLOW_BIG = 0.9
S4_TOL = 1e-07
EXP_STEP = 2.0 ** (-8)
EXP_RESET = 30
LS_MIN = 1e-06
HATS_MAX = 0.3
HAT_DISTINCT = 30
HAT_SUB = 8
S4_REL = 1e-09
DUAL_REFINE = 8
ES_WIN = 10
ES_KMIN = 20
ES_CAP = 0.05
ES_TREND = 2
ES_MEM_REG = 600000000.0
ES_MEM = 1200000000.0
LEAN_MEM = 2100000000.0
LEAN_CAP = 32
LEAN_TMP = 64000000.0
MAX_SWAPS = 10
SWAP_TRY = 2
SWAP_TOL = 1e-09
REFINE_CHECKS = (0, 4, 12, 30, 80)
REFINE_TOL = 0.01
REFINE_WIN = 0.6
REFINE_WMIN = 0.005
REFINE_WMAX = 5.0
REFINE_FUN_FACTOR = 3
SLOPE_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
SLOPE_TOL = 0.02
SLOPE_WIN = 0.8
SLOPE_SE = 0.005
SLOPE_PRINT = 0.001
RAW, RANK, BOTH = (0, 1, 2)
SLOPE_FORMS = (RAW, RANK, BOTH)
FORM_WIN = 0.7
ALPHA_MULT = (1.0,)
CENTRES = (False, True)
WEAK_F1 = 0.8
BINARY_SLOPES = True
BAR_REJ = 0.6
HQ_LOW_MAX = 500000
LOG_TARGET = True
LOG_TOL = 0.005
LOG_WIN = 0.6
LOG_CLIP = 0.1
STACK_RULES = 200
SE_MULT = 1.0
GP_ON = True
# The step is skipped with a warning. Any other error is a bug, and stops the fit.
NUMERICAL_ERRORS = (ValueError, ArithmeticError, RuntimeError)


def _counted(number, noun):
    """For example "1 rule" or "2 rules"."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


class _Monitor:
    """What the core tells its caller: progress lines and steps that failed."""

    def __init__(self, say=None):
        self.say = say
        self.failures = []

    def step(self, text):
        if self.say is not None:
            self.say(text)

    def failed(self, step, error):
        self.failures.append(step + ": " + str(error))


@dataclass(frozen=True)
class _Settings:
    task: str
    seed: int
    max_rules: object = MAX_RULES
    ext_rules: object = EXT_RULES
    stack_rules: object = STACK_RULES
    depths: object = DEPTHS
    slope_grid: object = SLOPE_GRID
    binary_slopes: object = BINARY_SLOPES
    gp_on: object = GP_ON
    log_target: object = LOG_TARGET
    refine_checks: object = REFINE_CHECKS
    cv_repeats: object = CV_REPEATS
    cv_folds: object = CV_FOLDS
    min_cov_frac: object = MIN_COV_FRAC
    weak_f1: object = WEAK_F1
    ext_depth_max: object = EXT_DEPTH_MAX
    merge_rules: object = True
    monitor: object = field(default_factory=_Monitor)


GP_PROTO = 100
GP_ROOM = 10
GP_ITER = 100
GP_FOLD_ITER = 15
GP_NMAX = 1000
GP_HONEST = 1
GP_KEPT = True
GP_RES = 0.05
GP_DROP = 0.001
GP_FEAT = 1500
GP_TRIM = 1.2
GP_WMAX = 0.5
GP_PRIOR = (-3.0, -2.0, -1.0, 0.0)
GP_PRIOR_SD = 1.0
HIGH, LOW, MISSING, SHAPE = (0, 1, 2, 3)
COMPACT_TOL = 1e-09
FINE, COARSE = (0, 1)
VOCABS = (COARSE, FINE)
