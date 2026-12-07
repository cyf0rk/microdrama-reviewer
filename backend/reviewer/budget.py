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
GEMINI_LEDGER = Path("cache/spend_gemini.json")
DEFAULT_CAP_USD = 10.0
DEFAULT_GEMINI_CAP_USD = 5.0
_THREADS = threading.Lock()

# each pool has its own ledger and cap, so one provider cannot use up the other's allowance
DEFAULT_POOL = "default"
GEMINI_POOL = "gemini"


class BudgetExceeded(ModelError):
    pass


def _cap(env: str, default: float) -> float:
    raw = os.environ.get(env, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise ModelError(f"{env} must be a non-negative number")
    return value


def cap_usd() -> float:
    return _cap("MAX_SPEND_USD", DEFAULT_CAP_USD)


def gemini_cap_usd() -> float:
    return _cap("MAX_GEMINI_USD", DEFAULT_GEMINI_CAP_USD)


def _pool(pool: str) -> tuple[Path, float, str]:
    if pool == DEFAULT_POOL:
        return LEDGER, cap_usd(), "MAX_SPEND_USD"
    if pool == GEMINI_POOL:
        return GEMINI_LEDGER, gemini_cap_usd(), "MAX_GEMINI_USD"
    raise ModelError(f"unknown spend pool {pool!r}")


@contextmanager
def _locked(ledger: Path):
    # the thread lock covers this process, the file lock covers a server and an eval running together
    with _THREADS:
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(ledger.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


def _read(ledger: Path) -> float:
    try:
        raw = ledger.read_text()
    except FileNotFoundError:
        return 0.0
    except OSError as e:
        raise ModelError(f"the spend ledger {ledger} cannot be read: {e.strerror}") from e
    try:
        total = json.loads(raw)["total_usd"]
    except (ValueError, KeyError, TypeError) as e:
        raise ModelError(f"the spend ledger {ledger} is corrupt, fix or remove it to continue") from e
    # a bad total must refuse, never count as zero
    if isinstance(total, bool) or not isinstance(total, (int, float)) or not math.isfinite(total) or total < 0:
        raise ModelError(f"the spend ledger {ledger} is corrupt, fix or remove it to continue")
    return float(total)


def _write(ledger: Path, total: float) -> None:
    tmp = ledger.with_suffix(".json.tmp")
    try:
        with open(tmp, "w") as f:
            f.write(json.dumps({"total_usd": total}))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, ledger)
    except OSError as e:
        raise ModelError(f"the spend ledger {ledger} cannot be written: {e.strerror}") from e


def reserve(amount: float, pool: str = DEFAULT_POOL) -> float:
    """Add a worst-case cost to the ledger before a paid call, refuse if it would pass the cap"""
    ledger, cap, env = _pool(pool)
    with _locked(ledger):
        total = _read(ledger)
        if total + amount > cap:
            raise BudgetExceeded(f"spending cap reached: ${total:.2f} of ${cap:.2f} used ({env})")
        _write(ledger, total + amount)
    return amount


def settle(reserved: float, actual: float, pool: str = DEFAULT_POOL) -> None:
    """Replace a reservation with the real cost, a call with an unknown outcome is never settled"""
    ledger = _pool(pool)[0]
    with _locked(ledger):
        _write(ledger, max(0.0, _read(ledger) + actual - reserved))
