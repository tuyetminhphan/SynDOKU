from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .base import Assignment, Candidate, Domains, Letter, Orbit, _default_value_key
from .orbits import OrbitBucketModel
from .during_search import SBDSNoGoodStore
from .dominance import SBDDDominance


@dataclass
class SymmetryBreaking:
    """
    Façade that composes:
      - OrbitBucketModel
      - SBDSNoGoodStore
      - SBDDDominance

    Plus an optional lex-leader orbit-order rule:
      for orbit (L1 < L2 < ...), enforce value_key(val(L1)) < value_key(val(L2)) < ...

    This is safe for one-to-one when orbit letters have the same initial domain,
    which we optionally verify.
    """

    bucket: OrbitBucketModel
    sbds: SBDSNoGoodStore
    sbdd: SBDDDominance

    enforce_orbit_order: bool = True

    # Safety: only enable orbit-order constraints for orbits whose letters had
    # identical initial domains (after your pruning/unary filtering)
    require_equal_init_domains: bool = True
    _active_orbits: Tuple[Orbit, ...] = field(default_factory=tuple)

    @classmethod
    def from_orbits(
        cls,
        orbits: Iterable[Iterable[Letter]],
        *,
        domains_at_init: Optional[Domains] = None,
        value_key: Callable[[Candidate], Tuple] = _default_value_key,
        enforce_orbit_order: bool = True,
        sbds_enabled: bool = True,
        sbdd_enabled: bool = True,
        sbds_max_permutations: int = 24,
        require_equal_init_domains: bool = True,
    ) -> "SymmetryBreaking":
        orb_objs = tuple(Orbit.from_any(o) for o in orbits)

        bucket = OrbitBucketModel(orb_objs, value_key=value_key)
        sbds = SBDSNoGoodStore(
            orb_objs,
            enabled=sbds_enabled,
            max_permutations=sbds_max_permutations,
        )
        sbdd = SBDDDominance(
            orb_objs,
            value_key=value_key,
            enabled=sbdd_enabled,
        )

        inst = cls(
            bucket=bucket,
            sbds=sbds,
            sbdd=sbdd,
            enforce_orbit_order=enforce_orbit_order,
            require_equal_init_domains=require_equal_init_domains,
        )

        inst._active_orbits = inst._choose_active_orbits(domains_at_init)
        return inst

    def _choose_active_orbits(
        self, domains_at_init: Optional[Domains]
    ) -> Tuple[Orbit, ...]:
        if not self.enforce_orbit_order:
            return tuple()

        if not self.require_equal_init_domains:
            return tuple(self.bucket.orbits)

        if domains_at_init is None:
            # If we cannot verify, be conservative: still enable (you can flip this)
            return tuple(self.bucket.orbits)

        active: List[Orbit] = []
        for orb in self.bucket.orbits:
            sig0 = None
            ok = True
            for L in orb.letters:
                s = frozenset(domains_at_init.get(L, []))
                if sig0 is None:
                    sig0 = s
                elif s != sig0:
                    ok = False
                    break
            if ok:
                active.append(orb)
        return tuple(active)

    def _consistent_orbit_order(self, assigned: Assignment) -> bool:
        """
        Fast reject: if orbit-order is enabled and both neighbors are assigned,
        enforce strictly increasing value_key.
        """
        if not self.enforce_orbit_order or not self._active_orbits:
            return True

        vk = self.bucket.value_key
        for orb in self._active_orbits:
            for i in range(len(orb.letters) - 1):
                a, b = orb.letters[i], orb.letters[i + 1]
                if a in assigned and b in assigned:
                    if not (vk(assigned[a]) < vk(assigned[b])):
                        return False
        return True

    def forward_prune_orbit_order(self, domains: Domains, assigned: Assignment) -> None:
        """
        Forward-prune domains using orbit-order implied bounds.

        This is cheap and very effective for 2-letter orbits.
        """
        if not self.enforce_orbit_order or not self._active_orbits:
            return

        vk = self.bucket.value_key

        for orb in self._active_orbits:
            # left-to-right lower bounds
            last = None
            lower: Dict[Letter, Optional[Tuple]] = {}
            for L in orb.letters:
                lower[L] = last
                if L in assigned:
                    last = vk(assigned[L])

            # right-to-left upper bounds
            last = None
            upper: Dict[Letter, Optional[Tuple]] = {}
            for L in reversed(orb.letters):
                upper[L] = last
                if L in assigned:
                    last = vk(assigned[L])

            # prune
            for L in orb.letters:
                if L in assigned:
                    continue
                lo = lower[L]
                hi = upper[L]
                kept: List[Candidate] = []
                for v in domains.get(L, []):
                    kv = vk(v)
                    ok = True
                    if lo is not None:
                        ok = ok and (kv > lo)
                    if hi is not None:
                        ok = ok and (kv < hi)
                    if ok:
                        kept.append(v)
                domains[L] = kept

    def pre_branch(
        self,
        domains: Domains,
        assigned: Assignment,
        *,
        focus_letter: Optional[Letter] = None,
    ) -> bool:
        """
        Call right after:
          - assigned[L] = val
          - all-different forward-check

        Returns False to prune immediately.
        """
        # SBDS learned nogoods
        if self.sbds.violated(assigned):
            return False

        # Orbit-order fast reject + forward pruning
        if not self._consistent_orbit_order(assigned):
            return False
        self.forward_prune_orbit_order(domains, assigned)

        # SBDD dominance pruning
        if self.sbdd.should_prune(assigned):
            return False

        return True

    def post_failure(
        self, assigned: Assignment, *, focus_letter: Optional[Letter] = None
    ) -> None:
        """Call when a branch is proven impossible (before undoing)."""
        self.sbds.on_failure(assigned, focus_letter=focus_letter)

    def mark_done(self, assigned: Assignment) -> None:
        """
        Call when the subtree rooted at `assigned` is fully explored.
        """
        self.sbdd.mark_done(assigned)
