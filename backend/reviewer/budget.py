import fcntl
import json
import math
import os
import threading
from contextlib import contextmanager
from pathlib import Path

from reviewer.model import ModelError

# relative like the episode cache, read at call time so tests can patch it
LEDGER = Path("cache/spend.json")
DEFAULT_CAP_USD = 10.0
_THREADS = threading.Lock()


class BudgetExceeded(ModelError):
    pass


def cap_usd() -> float:
    raw = os.environ.get("MAX_SPEND_USD", "").strip()
    if not raw:
        return DEFAULT_CAP_USD
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise ModelError("MAX_SPEND_USD must be a non-negative number")
    return value


@contextmanager
def _locked():
    # the thread lock covers this process, the file lock covers a server and an eval running together
    with _THREADS:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with open(LEDGER.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


def _read() -> float:
    try:
        raw = LEDGER.read_text()
    except FileNotFoundError:
        return 0.0
    except OSError as e:
        raise ModelError(f"the spend ledger {LEDGER} cannot be read: {e.strerror}") from e
    try:
        total = json.loads(raw)["total_usd"]
    except (ValueError, KeyError, TypeError) as e:
        raise ModelError(f"the spend ledger {LEDGER} is corrupt, fix or remove it to continue") from e
    # a bad total must refuse, never count as zero
    if isinstance(total, bool) or not isinstance(total, (int, float)) or not math.isfinite(total) or total < 0:
        raise ModelError(f"the spend ledger {LEDGER} is corrupt, fix or remove it to continue")
    return float(total)


def _write(total: float) -> None:
    tmp = LEDGER.with_suffix(".json.tmp")
    try:
        with open(tmp, "w") as f:
            f.write(json.dumps({"total_usd": total}))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, LEDGER)
    except OSError as e:
        raise ModelError(f"the spend ledger {LEDGER} cannot be written: {e.strerror}") from e


def reserve(amount: float) -> float:
    """Add a worst-case cost to the ledger before a paid call, refuse if it would pass the cap"""
    cap = cap_usd()
    with _locked():
        total = _read()
        if total + amount > cap:
            raise BudgetExceeded(f"spending cap reached: ${total:.2f} of ${cap:.2f} used (MAX_SPEND_USD)")
        _write(total + amount)
    return amount


def settle(reserved: float, actual: float) -> None:
    """Replace a reservation with the real cost, a call with an unknown outcome is never settled"""
    with _locked():
        _write(max(0.0, _read() + actual - reserved))
