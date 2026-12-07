"""Cooperative E-stop `AbortToken` implementations (keyboard, POSIX signals, no-op)."""

from __future__ import annotations

import signal
import threading
from types import FrameType, TracebackType
from typing import Protocol, Self

from rbe_501_so101.core.protocols import AbortToken
from rbe_501_so101.core.types import SafetyAbort, SafetyAbortSeverity

DEFAULT_ABORT_KEY = "q"


class KeyPoller(Protocol):
    """Minimal non-blocking key polling interface satisfied by `TerminalKeys` and `ScriptedKeys`."""

    def poll(self, timeout_s: float) -> str | None:
        """Return one pressed key within `timeout_s`, or None."""
        ...


class NoOpAbortToken:
    """No-op cooperative abort token used in simulation runs and unit tests."""

    def check(self) -> None:
        """Never aborts."""


class KeyAbortToken:
    """Cooperative abort token polling a non-blocking `KeyPoller` for `abort_key`."""

    def __init__(self, keys: KeyPoller, abort_key: str = DEFAULT_ABORT_KEY) -> None:
        self._keys = keys
        self._abort_key = abort_key

    def check(self) -> None:
        """Poll for a keypress and raise `SafetyAbort` when `abort_key` is pressed."""
        pressed = self._keys.poll(0.0)
        if pressed == self._abort_key:
            raise SafetyAbort(f"operator abort key '{self._abort_key}' pressed", severity=SafetyAbortSeverity.SOFT)


class SignalAbortToken:
    """Context manager trapping POSIX signals (SIGINT/SIGTERM) into cooperative `SafetyAbort` checks."""

    def __init__(self, signals: tuple[signal.Signals, ...] = (signal.SIGINT, signal.SIGTERM)) -> None:
        self._signals = signals
        self._event = threading.Event()
        self._received: signal.Signals | None = None
        self._previous: dict[signal.Signals, object] = {}

    @property
    def triggered(self) -> bool:
        """True once any monitored signal has been received."""
        return self._event.is_set()

    def _handle(self, signum: int, _frame: FrameType | None) -> None:
        """Record the received signal without interrupting in-flight USB serial writes."""
        try:
            self._received = signal.Signals(signum)
        except ValueError:
            self._received = None
        self._event.set()

    def __enter__(self) -> Self:
        self._previous.clear()
        for sig in self._signals:
            self._previous[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handle)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        for sig, handler in self._previous.items():
            signal.signal(sig, handler)  # type: ignore[arg-type]
        self._previous.clear()

    def check(self) -> None:
        """Raise `SafetyAbort` if a monitored OS signal has arrived."""
        if self._event.is_set():
            name = self._received.name if self._received is not None else "UNKNOWN"
            raise SafetyAbort(f"cooperative abort triggered by OS signal {name}", severity=SafetyAbortSeverity.SOFT)


class CompositeAbortToken:
    """Checks an ordered tuple of `AbortToken` sources, raising on the first active abort."""

    def __init__(self, tokens: tuple[AbortToken, ...]) -> None:
        self._tokens = tokens

    def check(self) -> None:
        """Poll every child abort token in order."""
        for token in self._tokens:
            token.check()
