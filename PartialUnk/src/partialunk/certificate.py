from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class CertificateEvent:
    kind: str
    message: str
    reaction: Optional[str] = None
    side: Optional[str] = None
    letters: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Certificate:
    """Machine-readable explanation of why a problem was solved or not."""

    status: str = "RUNNING"
    reason: str = ""
    summary: Dict[str, Any] = field(default_factory=dict)
    events: List[CertificateEvent] = field(default_factory=list)
    event_counts: Dict[str, int] = field(default_factory=dict)
    max_events: int = 2_000

    def add(
        self,
        kind: str,
        message: str,
        reaction: Optional[str] = None,
        side: Optional[str] = None,
        letters: Optional[List[str]] = None,
        **details: Any,
    ) -> None:
        self.event_counts = dict(Counter(self.event_counts) + Counter({kind: 1}))
        if len(self.events) >= self.max_events:
            return
        self.events.append(
            CertificateEvent(
                kind=kind,
                message=message,
                reaction=reaction,
                side=side,
                letters=letters or [],
                details=details,
            )
        )

    def finalize(self, status: str, reason: str, **summary: Any) -> None:
        self.status = status
        self.reason = reason
        self.summary.update(summary)

    def to_dict(self) -> Dict[str, Any]:
        # Keep the stable nested summary, but also expose the most commonly used
        # diagnostic blocks at the top level for notebook ergonomics.
        out = {
            "status": self.status,
            "reason": self.reason,
            "summary": self.summary,
            "event_counts": self.event_counts,
            "events": [asdict(e) for e in self.events],
        }
        for key in ("diagnosis", "frontier", "partial_order", "species_orbits"):
            if key in self.summary:
                out[key] = self.summary[key]
        return out
