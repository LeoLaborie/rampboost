"""Constants of the core, by subject, then the settings of one fit.

The public classes set some fields of ``_Settings``. The other fields keep the values of the
constants. Most values were chosen by experiment, not derived.

Words used below and in the other modules:

- condition: ``column is high(a..b)``, ``low(a..b)`` or ``missing``. Its membership says how much a
  row meets it, from 0 to 1. A rule multiplies the memberships of its conditions.
- path: a list of rules, in the order they were found. Each rule comes from its own search, which
  knows the rules before it.
- setting: a set of candidate conditions, and the largest number of conditions in a rule.
- penalty ratio: a penalty divided by ``rows * row_curvature``. ``row_curvature`` is 1 in
  regression, and p (1 - p) in classification, with p the share of class 1, kept between 0.01 and
  0.99. The same ratio then suits any number of rows.
- held-out loss: squared error, or log loss, on the rows that a fold leaves out of its training.
"""

import math
from dataclasses import dataclass, field

import numpy as np

# ---- Candidate conditions

# Kinds of conditions. SHAPE only comes from merged rules: a curve given by points.
HIGH, LOW, MISSING, SHAPE = (0, 1, 2, 3)
# The two sets of candidates, called vocabularies, and the order in which they are tried.
FINE, COARSE = (0, 1)
VOCABS = (COARSE, FINE)
# The ends of the fine ramps are these quantiles of a column...
P_FINE = np.array([0.03, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97])
# ...1, 2 or 4 places apart in this list, plus the ramp from the first one to the last one.
SPANS = (1, 2, 4)
# The ends of the coarse ramps are any two of these quantiles.
P_COARSE = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
# "is missing" is a candidate if at least this many rows lack the value, and as many have it.
MIN_MISSING = 5
# Width of the tables that list the conditions of each rule. Longer rules widen them.
MIN_PLACES = 3

# ---- Size of a model

# Most rules in a path, before longer paths are tried.
MAX_RULES = 100
# Most rules in the longer paths (regression).
EXT_RULES = 200
# Most rules in all parts of a regression model together.
STACK_RULES = 200
# Largest numbers of conditions in a rule that the cross-validation compares.
DEPTHS = (1, 2, 3)

# ---- Search for one rule

# Candidates kept at each length, to be tried with one more condition...
BEAM = 10
# ...and most of them that use the same columns.
BEAM_CAP = 2
# Best-scored candidates that are looked at to fill the beam and find a new rule.
CANDIDATES_SCAN = 500
# A longer rule must beat the best shorter one by this share of its gain...
DEPTH_PEN = 0.02
# ...and, for each extra condition, by this many times the gain that noise gives on average.
DEPTH_CHI2 = 2.0 * math.log(BEAM)
# A new rule must keep this share of its variation once the rules in the model are regressed out.
NOVELTY_MIN = 0.02
# The memberships of a rule, summed over the rows, must reach this share of the rows...
MIN_COV_FRAC = 0.02
# ...and this number. The sum of 1 minus the memberships must reach both too.
MIN_COV_ABS = 5.0

# ---- Weights of the rules

# Penalty on the square of the intercept: almost none.
PEN0 = 1e-6
# Penalty ratio of the weights while a path grows.
ALPHA_GEN = 0.005
# Penalty ratios that the cross-validation compares.
ALPHA_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
# Classification: the smallest ratios, this many of them, are only for models with few rules...
SMALL_RATIOS = 3
# ...at most this many.
SMALL_RATIOS_MAX_RULES = 10
# Most Newton steps in a logistic fit.
MAX_NEWTON = 50

# ---- Cross-validation

# The rows are split into this many folds...
CV_FOLDS = 5
# ...this many times, each time in another order...
CV_REPEATS = 2
# ...but only once from this many rows on.
REPEAT_ROWS = 10000
# In that case, only as many folds are used as it takes to hold out this many rows...
HOLD_ROWS = 8000
# ...and never fewer than this.
FOLD_MIN = 3
# The chosen size is the smallest one whose held-out loss is at most this share above the best.
SELECT_TOL = 0.01
# A class is weak if its F1 score, on held-out rows, is below this value. If one of the two classes
# is weak, the threshold is chosen for the macro F1.
WEAK_F1 = 0.8
# If class 1 is weak, the loss can be this many standard errors above the best, if that is more.
SE_MULT = 1.0

# ---- Longer paths (regression)

# They are tried if the chosen size is at least this share of the largest one.
EXT_TRIGGER = 0.8
# They are kept if the held-out loss falls by this share...
EXT_TOL = 0.02
# ...and is lower in this share of the folds.
EXT_WIN = 0.7
# Extra conditions allowed in each added rule, up to a largest number of conditions.
EXT_DEPTH_ADD = 1
EXT_DEPTH_MAX = 4
# Leave-one-row-out errors are r * (1 - leverage) ** LEV_POWER. Leverages above LEV_MAX count as it.
LEV_MAX = 0.9
LEV_POWER = -1.0
# With at most this many rows, the penalty of their slopes is chosen again on all rows.
TRANSFER_MAX_N = 3000
# Smallest penalty ratio tried then, as a share of the one from the cross-validation.
EXTRAP_MIN = 0.1
# Random samples of each fold that show how the best penalty changes with the number of rows.
EXTRAP_REPS = 2
# Largest ratio between two penalties tried in a row.
PRESS_STEP = 1.25

# ---- Swaps: the weakest rule leaves, the best new one comes in

# Most swaps in a model.
MAX_SWAPS = 10
# Number of weakest rules tried for each swap.
SWAP_TRY = 2
# A swap must lower the penalised training loss L by this much, times 1 + L.
SWAP_TOL = 1e-9

# ---- Moving the ends of the ramps

# Numbers of steps of the optimiser that the cross-validation compares. 0 leaves the ends alone.
REFINE_CHECKS = (0, 4, 12, 30, 80)
# Moved ends are kept if the held-out loss falls by this share...
REFINE_TOL = 0.01
# ...and is lower in this share of the folds.
REFINE_WIN = 0.6
# Smallest and largest half-width of a ramp, in standard deviations of its column.
REFINE_WMIN = 0.005
REFINE_WMAX = 5.0
# Most evaluations of the loss: this many times the largest number of steps, plus 5.
REFINE_FUN_FACTOR = 3

# ---- Linear formulas at the end of the rules

# Whether classifiers can have them too.
BINARY_SLOPES = True
# Penalty ratios of the slopes that the cross-validation compares.
SLOPE_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
# What the slopes multiply: the standardised columns, their ranks on a normal scale, or both.
RAW, RANK, BOTH = (0, 1, 2)
SLOPE_FORMS = (RAW, RANK, BOTH)
# Whether each rule first subtracts from the columns their mean, weighted by its memberships.
CENTRES = (False, True)
# Slopes are kept if the held-out loss falls by this share...
SLOPE_TOL = 0.02
# ...and is lower in this share of the folds.
SLOPE_WIN = 0.8
# The chosen penalty is the largest one whose loss is at most this share above the best.
SLOPE_SE = 0.005
# Any other form must have a lower loss than plain columns in this share of the folds.
FORM_WIN = 0.7

# ---- Exponential part: a second model, of the logarithm of a positive target

LOG_TARGET = True
# It is kept if the held-out squared error falls by this share...
LOG_TOL = 0.005
# ...and is lower in this share of the folds.
LOG_WIN = 0.6
# Its output stays within the training range of the logarithm, widened by this share on each side.
LOG_CLIP = 0.1

# ---- Prototype rules: a Gaussian process written as rules (regression)

GP_ON = True
# Most prototype rules.
GP_PROTO = 100
# They are not tried if STACK_RULES leaves room for fewer rules than this.
GP_ROOM = 10
# Most numbers to fit in all these rules together: each rule has a weight and one slope per column.
GP_FEAT = 1500
# Steps of the optimiser that sets the widths: on all rows, then in each fold from that result.
GP_ITER = 100
GP_FOLD_ITER = 15
# The widths are learned on at most this many rows, the rules on at most 4 times as many.
GP_NMAX = 1000
# Prior of log(1 / width ** 2), for a width in standard deviations of the column. Its mean is one
# of these numbers, minus log(number of columns). They are compared by cross-validation.
GP_PRIOR = (-3.0, -2.0, -1.0, 0.0)
# Its standard deviation.
GP_PRIOR_SD = 1.0
# A column is left out if (its range / width) ** 2 is below this value.
GP_DROP = 0.001
# No more prototypes once the variance they leave is this share of the noise variance.
GP_RES = 0.05
# They are kept if their held-out squared error is at most this many times that of the other rules.
GP_TRIM = 1.2
# Largest weight they get in the sum.
GP_WMAX = 0.5

# ---- Weights of the parts of a regression model

# They are wrong if the squared error on the training rows is this share above that of the mean of y.
# On pure noise with few rows, it can be 8 % above with good weights.
MEAN_TOL = 0.1

# ---- Merging rules on the same columns

# The merged model is kept if its output F changes by at most this much, times 1 + max|F|.
MERGE_TOL = 1e-9

# ---- Shortcuts for speed: settings that are far behind stop early

# A setting stops if its loss was above the bar for this many rules in a row...
ES_WIN = 10
# ...has at least this many rules, and would stay above the bar even if it kept falling as fast.
ES_KMIN = 20
# The bar is one standard error above the best loss, and at least SELECT_TOL above it. Regression
# with several settings has a second test, and either test can stop a setting. Its bar is at most
# this share above the best loss, but at least SELECT_TOL...
ES_CAP = 0.05
# ...and it counts the fastest fall over this many windows of ES_WIN rules.
ES_TREND = 2
# Most memory for this, in bytes: regression, then classification.
ES_MEM_REG = 6e8
ES_MEM = 1.2e9
# Above ES_MEM, a version that stores less is used up to this many bytes.
LEAN_MEM = 2.1e9
# Its arrays start with room for this many rules, and its products take blocks of LEAN_TMP bytes.
LEAN_CAP = 32
LEAN_TMP = 6.4e7
# Rounds of more precise computation before a close call is decided without shortcuts.
PRECISE_ROUNDS = 6

# ---- Shortcuts for speed: many rows

# Classification, from this many rows on: products in float32, fewer Hessians.
BIG_ROWS = 10000
# Regression, above this many rows: each rule updates the last solution, no settings stop early.
BIG_REG_ROWS = TRANSFER_MAX_N

# ---- Shortcuts for speed: conditions as sums of a few basis columns

# Used if the basis has at most this share of the number of candidate conditions...
HATS_MAX = 0.3
# ...and only for columns with this many distinct values.
HAT_DISTINCT = 30
# Regression: the products made for a rule of the beam are kept, and only the rules that joined the
# model since then are counted. With this many of them or more, the rows where the rule of the beam
# is 0 are left out, if they are more than a fifth of the rows.
HAT_SUB = 8
# Up to this share, the basis can still prove that no longer rule is good enough.
BAR_REJ = 0.6
# When the search itself goes through the basis, a similar proof avoids one more product, if the
# basis has at most this many numbers (rows x columns).
HQ_LOW_MAX = 500000

# ---- Shortcuts for speed: float32 products with an estimate of their error (regression)

# Safety factor of the estimate, which is not a proven bound.
CERT_KAPPA = 40.0
# Stored products are dropped once rounding may have moved them by this much.
CERT_DRIFT = 1e-8
# Not used with fewer columns in the model than this...
CERT_KMIN = 32
# ...nor while the estimate has left a doubt in this share of its recent uses, or more.
CERT_FAIL = 0.35

# ---- Solvers: weights and slopes of a logistic model
#
# They reuse one factorised Hessian for several steps. A step is judged by its decrement g'H^-1 g,
# about twice the loss that is left to gain.

# Most steps. In the folds, a fit with one unknown per column can take 4 times as many.
KLR_ITER = 300
# Stop once the decrement is below this value, times 1 + the loss.
KLR_TOL = 1e-12
# At this value or below, times 1 + the loss, steps with an old Hessian are taken without checking
# that the loss falls (not in the folds, when there is one unknown per column).
KLR_FLOOR = 1e-8
# Compute a new Hessian if a step leaves more than this share of the decrement.
KLR_SLOW = 0.5
# Solve for the weights if there are at most this many per row, else for one number per row.
PRIMAL_RATIO = 0.5
# The same limit in the folds, where the products of the columns serve for several penalties.
FOLD_PRIMAL_RATIO = 1.0
# KLR_SLOW in the folds, from BIG_ROWS rows on.
FOLD_SLOW_BIG = 0.9
# KLR_TOL in the folds, from BIG_ROWS rows on.
FOLD_TOL_BIG = 1e-7

# ---- Solvers: float32 factors in regression

# Most corrections of a float32 solution before float64 is used.
DUAL_REFINE = 8
# Error assumed in a squared error from such a solution, as a share of it plus sum(prediction ** 2).
# This is a choice, not a proven bound.
FLOAT32_MARGIN = 1e-9

# ---- Solvers: logistic losses of a path, one more rule at a time

# Most steps for each new rule.
PATH_ITER = 200
# Stop once the decrement is below this value, times 1 + the number of rows.
PATH_TOL = 1e-18
# Compute a new Hessian if a step leaves more than this share of the decrement: one fold alone...
PATH_SLOW = 0.01
# ...all folds together...
PATHS_SLOW = 0.1
# ...and all folds in float32.
FAST_SLOW = 0.1
# PATH_TOL in float32, then for a loss that must be computed again because of a close call.
LOOSE_TOL = 1e-7
FAST_TOL = 1e-13
# Safety factor of the estimated error of the losses computed in float32.
FAST_SAFE = 3.0
# A step is not halved below this size.
LS_MIN = 1e-6
# exp(-F) is updated by a short sum when F moves by at most this much, EXP_RESET times in a row.
EXP_STEP = 2.0 ** (-8)
EXP_RESET = 30

# Errors of scipy and numpy that mean "no solution": the step is skipped with a warning. Any other
# error is a bug, and stops the fit.
NUMERICAL_ERRORS = (ValueError, ArithmeticError, RuntimeError)


def _counted(number, noun):
    """For example "1 rule" or "2 rules"."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _varies(deviation, largest):
    """Whether a column with this standard deviation has more than one value. ``largest`` is its
    largest absolute value. Rounding gives a small deviation, instead of 0, to a constant column. The
    unit matters: a capacity in farads can have a real deviation of 1e-13."""
    return deviation > 1e-12 * np.minimum(1.0, largest)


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
    """What one fit is allowed to do. Most fields have the name of a constant, which says what they
    mean."""

    task: str  # "regression" or "binary"
    seed: int  # of the folds and of the random samples of rows
    max_rules: int = MAX_RULES
    ext_rules: int = EXT_RULES  # no longer paths if it is not above max_rules
    stack_rules: int = STACK_RULES
    depths: tuple = DEPTHS
    slope_grid: tuple = SLOPE_GRID  # empty: rules without slopes
    binary_slopes: bool = BINARY_SLOPES
    gp_on: bool = GP_ON
    log_target: bool = LOG_TARGET
    refine_checks: tuple = REFINE_CHECKS
    cv_repeats: int = CV_REPEATS
    cv_folds: int = CV_FOLDS
    min_cov_frac: float = MIN_COV_FRAC
    weak_f1: float = WEAK_F1  # 0: no class is weak
    ext_depth_max: int = EXT_DEPTH_MAX
    merge_rules: bool = True  # see ``_rulebase.py``
    monitor: _Monitor = field(default_factory=_Monitor)
