"""Thread limit for the linear algebra libraries, set by fit and predict themselves."""

import ctypes
import functools
import sys
import threading
from contextlib import contextmanager

import numpy as np
from threadpoolctl import ThreadpoolController

_ACCELERATE = "/System/Library/Frameworks/Accelerate.framework/Accelerate"

# The limit belongs to the whole process. The first call that needs it sets it, the last one
# to finish restores it: two fits in two Python threads must not undo each other's setting.
_lock = threading.Lock()
_active_calls = 0
_limiter = None


@contextmanager
def blas_threads(n):
    """Run the block with at most n BLAS threads. None changes nothing.

    The limit never raises the current setting: with scipy 1.15, giving OpenBLAS more threads than
    it started with crashes Python. When calls overlap, the limit of the first one applies to all.
    """
    global _active_calls, _limiter
    if n is None:
        yield
        return
    with _lock:
        if _active_calls == 0:
            _free_openblas()
            libraries = _controller().select(user_api="blas").lib_controllers
            limit = min([int(n), *(library.num_threads for library in libraries)])
            _limiter = _controller().limit(limits=limit, user_api="blas")
        _active_calls += 1
    try:
        with _accelerate_single_thread(n == 1):
            yield
    finally:
        with _lock:
            _active_calls -= 1
            if _active_calls == 0:
                _free_openblas()
                _limiter.restore_original_limits()
                _free_openblas()  # so that other libraries can set their own limit
                _limiter = None


@functools.cache
def _controller():
    """Kept, because listing the loaded libraries is slow next to a small predict."""
    return ThreadpoolController()


def _free_openblas():
    """Forget which Python thread controls OpenBLAS, so that the next one to set a limit does.

    Since version 3.8, threadpoolctl obeys the first Python thread that sets the limit and ignores
    the others without a message, until that thread leaves a `with threadpool_limits()` block.
    That does not fit overlapping calls, where one thread sets the limit and another restores it.
    """
    for library in _controller().lib_controllers:
        if hasattr(library, "clear_controlling_thread"):
            library.clear_controlling_thread(force=True)


@contextmanager
def _accelerate_single_thread(wanted):
    """threadpoolctl does not control Accelerate. Its switch acts on the calling thread only."""
    switch = _accelerate_switch() if wanted else None
    if switch is None:
        yield
        return
    set_threading, get_threading = switch
    before = get_threading()
    set_threading(1)  # BLAS_THREADING_SINGLE_THREADED
    try:
        yield
    finally:
        set_threading(before)


def _accelerate_switch():
    """The setter and getter of Apple Accelerate (macOS 15 or later), or None."""
    if sys.platform != "darwin":
        return None
    try:
        library = ctypes.CDLL(_ACCELERATE)
        setter, getter = library.BLASSetThreading, library.BLASGetThreading
    except (OSError, AttributeError):
        return None
    setter.argtypes, setter.restype = [ctypes.c_uint], ctypes.c_int
    getter.argtypes, getter.restype = [], ctypes.c_uint
    return setter, getter


@functools.cache
def check_float32_products():
    """Stop if this machine computes float32 matrix products wrongly. Checked once per process.

    Some builds of OpenBLAS 0.3.30 do so on Apple M4: products full of zeros, no error. The
    core relies on float32 products, so the models would be wrong without a message.
    """
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((97, 300)), rng.standard_normal((300, 64))
    single = a.astype(np.float32) @ b.astype(np.float32)
    if not np.allclose(single, a @ b, rtol=0, atol=1e-2):
        raise RuntimeError(
            "The linear algebra library of this machine gives wrong float32 products. "
            "Update numpy and scipy, then try again."
        )
