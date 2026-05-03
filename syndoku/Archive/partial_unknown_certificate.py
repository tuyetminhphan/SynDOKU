from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List

from ..Utils.trace import PruningTrace


@dataclass
class CertificateEvent:
    """
    One diagnostic event stored in :class:`PartialUnknownCertificate`.

    :param kind: Event category.
    :type kind: str
    :param message: Human-readable event message.
    :type message: str
    :param payload: Structured event payload.
    :type payload: Dict[str, Any]

    **Example**

    .. code-block:: python

        >>> event = CertificateEvent("start", "solver started", {"n": 1})
        >>> event.to_dict()["kind"]
        'start'
    """

    kind: str
    message: str
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the event to a JSON-friendly dictionary.

        :return: Serializable event dictionary.
        :rtype: Dict[str, Any]
        """
        return {"kind": self.kind, "message": self.message, **self.payload}


@dataclass
class PartialUnknownCertificate:
    """
    Lightweight certificate-style diagnostics for partial-unknown solving.

    The certificate mirrors the role of PartialUnk's certificate object but uses
    simple dictionaries and :class:`~syndoku.Utils.trace.PruningTrace` objects so
    it fits SynDOKU's current code style.

    :param max_events: Maximum number of detailed events to retain.
    :type max_events: int
    :param events: Stored diagnostic events.
    :type events: List[CertificateEvent]
    :param event_counts: Event counts by kind.
    :type event_counts: Counter[str]
    :param finalized: Whether :meth:`finalize` has been called.
    :type finalized: bool

    **Example**

    .. code-block:: python

        >>> cert = PartialUnknownCertificate(max_events=2)
        >>> cert.add("start", "solver started")
        >>> cert.to_dict()["event_counts"]["start"]
        1
    """

    max_events: int = 10_000
    events: List[CertificateEvent] = field(default_factory=list)
    event_counts: Counter[str] = field(default_factory=Counter)
    finalized: bool = False

    def add(self, kind: str, message: str, **payload: Any) -> None:
        """
        Add a diagnostic event.

        :param kind: Event category.
        :type kind: str
        :param message: Human-readable event message.
        :type message: str
        :param payload: Structured event payload.
        :type payload: Any
        :return: None.
        :rtype: None
        """
        skind = str(kind)
        self.event_counts[skind] += 1
        if len(self.events) < self.max_events:
            self.events.append(CertificateEvent(skind, str(message), dict(payload)))

    def add_trace(self, trace: PruningTrace, message: str = "pruning trace") -> None:
        """
        Add a :class:`PruningTrace` as a certificate event.

        :param trace: Trace object to store.
        :type trace: PruningTrace
        :param message: Human-readable message.
        :type message: str
        :return: None.
        :rtype: None
        """
        payload = trace.to_dict()
        kind = str(payload.get("kind", "trace"))
        event = str(payload.get("event", "trace"))
        self.add(f"{kind}:{event}", message, trace=payload)

    def finalize(self, status: str, reason: str, **payload: Any) -> None:
        """
        Store a final status event.

        :param status: Final status label.
        :type status: str
        :param reason: Final reason label.
        :type reason: str
        :param payload: Additional final metadata.
        :type payload: Any
        :return: None.
        :rtype: None
        """
        if self.finalized:
            return
        self.finalized = True
        self.add("final", "solve finished", status=status, reason=reason, **payload)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the certificate to a JSON-friendly dictionary.

        :return: Serializable certificate dictionary.
        :rtype: Dict[str, Any]
        """
        return {
            "event_counts": dict(self.event_counts),
            "events": [event.to_dict() for event in self.events],
            "truncated": sum(self.event_counts.values()) > len(self.events),
            "max_events": self.max_events,
            "finalized": self.finalized,
        }
