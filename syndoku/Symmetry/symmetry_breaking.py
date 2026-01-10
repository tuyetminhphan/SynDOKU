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
    Composite symmetry-breaking facade for backtracking search.

    This class composes three symmetry utilities:

    - :class:`~.orbits.OrbitBucketModel` for orbit-invariant bucketing/logging
      and a shared :attr:`~.orbits.OrbitBucketModel.value_key`.
    - :class:`~.during_search.SBDSNoGoodStore` for SBDS (Symmetry Breaking During
      Search) via learned no-goods.
    - :class:`~.dominance.SBDDDominance` for SBDD (Symmetry Breaking by Dominance
      Detection) via visited canonical states.

    Additionally, it can enforce an optional *lex-leader / orbit-order* rule:

    For an orbit ``(L1 < L2 < ...)`` (in canonical letter order), enforce::

        value_key(val(L1)) < value_key(val(L2)) < ...

    This is typically safe for one-to-one assignments when orbit letters start
    with the same initial domain. You can optionally require that this condition
    holds (see :attr:`require_equal_init_domains`).

    :param bucket: Orbit bucketing utilities (shared orbits and ``value_key``).
    :type bucket: OrbitBucketModel
    :param sbds: SBDS no-good store for learning/pruning symmetric failures.
    :type sbds: SBDSNoGoodStore
    :param sbdd: SBDD dominance detector based on canonical visited states.
    :type sbdd: SBDDDominance
    :param enforce_orbit_order: Whether to enable the orbit-order (lex-leader)
                               constraint and its forward pruning.
    :type enforce_orbit_order: bool
    :param require_equal_init_domains: If ``True``, only enforce orbit-order on
                                      orbits whose letters had identical initial
                                      domains in ``domains_at_init``.
    :type require_equal_init_domains: bool
    :param _active_orbits: Orbits for which orbit-order is active (internal).
    :type _active_orbits: Tuple[Orbit, ...]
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
        """
        Construct a :class:`~SymmetryBreaking` instance from raw orbit iterables.

        This creates internal :class:`~.base.Orbit` objects, then instantiates:

        - :class:`~.orbits.OrbitBucketModel`
        - :class:`~.during_search.SBDSNoGoodStore`
        - :class:`~.dominance.SBDDDominance`

        It also selects which orbits are eligible for orbit-order constraints
        based on ``enforce_orbit_order`` and ``require_equal_init_domains``.

        :param orbits: Iterable of orbits, each orbit an iterable of letters.
        :type orbits: Iterable[Iterable[Letter]]
        :param domains_at_init: Domains snapshot used to validate orbit-order
                               safety (optional).
        :type domains_at_init: Optional[Domains]
        :param value_key: Key function used for deterministic ordering of
                          candidate values (sorting within orbits).
        :type value_key: Callable[[Candidate], Tuple]
        :param enforce_orbit_order: Enable lex-leader orbit-order constraints.
        :type enforce_orbit_order: bool
        :param sbds_enabled: Enable SBDS learned no-goods.
        :type sbds_enabled: bool
        :param sbdd_enabled: Enable SBDD dominance pruning.
        :type sbdd_enabled: bool
        :param sbds_max_permutations: Cap on permutations considered by SBDS for
                                      large orbits.
        :type sbds_max_permutations: int
        :param require_equal_init_domains: If ``True``, only enforce orbit-order
                                          for orbits whose initial domains match.
        :type require_equal_init_domains: bool
        :return: A configured :class:`~SymmetryBreaking` instance.
        :rtype: SymmetryBreaking
        """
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
        """
        Select which orbits should participate in orbit-order constraints.

        If orbit-order is disabled, returns an empty tuple.

        If :attr:`require_equal_init_domains` is ``False``, all bucket orbits are
        active.

        If :attr:`require_equal_init_domains` is ``True``:
        - If ``domains_at_init`` is provided, only orbits whose letters have the
          same initial domain (as sets) are enabled.
        - If ``domains_at_init`` is missing, this implementation is conservative
          *in the direction of enabling* orbit-order anyway (you can change this
          policy if you prefer).

        :param domains_at_init: Optional initial domains snapshot.
        :type domains_at_init: Optional[Domains]
        :return: Active orbits for orbit-order pruning.
        :rtype: Tuple[Orbit, ...]
        """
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
        Check local consistency of orbit-order constraints on the current assignment.

        This is a fast reject: for each active orbit, if two neighboring letters
        in the orbit are both assigned, enforce strictly increasing ordering under
        ``value_key``:

        ``value_key(assigned[a]) < value_key(assigned[b])``.

        :param assigned: Partial or complete assignment mapping.
        :type assigned: Assignment
        :return: ``True`` if all checked neighbor constraints are satisfied;
                 otherwise ``False``.
        :rtype: bool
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

        Given strict orbit-order constraints, each unassigned letter ``L`` in an
        orbit can often be restricted by:

        - a lower bound from the closest assigned letter to its left
        - an upper bound from the closest assigned letter to its right

        A candidate ``v`` remains feasible for ``L`` only if::

            value_key(v) > lower_bound   (if present)
            value_key(v) < upper_bound   (if present)

        This is typically cheap and very effective for 2-letter orbits.

        .. warning::
           This method mutates ``domains`` in-place.

        :param domains: Current mutable domains mapping.
        :type domains: Domains
        :param assigned: Current partial assignment mapping.
        :type assigned: Assignment
        :return: ``None``.
        :rtype: None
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
        Apply symmetry-breaking checks right before branching continues.

        This should be called immediately after:

        1. performing the assignment step (e.g., ``assigned[L] = val``), and
        2. running any all-different forward checking / constraint propagation.

        The method applies, in order:

        - SBDS learned no-good pruning
        - Orbit-order fast reject + orbit-order forward pruning (if enabled)
        - SBDD dominance pruning

        Returning ``False`` indicates the branch should be pruned immediately.

        Notes
        -----
        ``focus_letter`` is currently unused here, but included to match the
        symmetry-breaking lifecycle and allow future optimizations.

        .. warning::
           This method may mutate ``domains`` in-place via
           :meth:`~SymmetryBreaking.forward_prune_orbit_order`.

        :param domains: Current mutable domains mapping.
        :type domains: Domains
        :param assigned: Current partial assignment mapping.
        :type assigned: Assignment
        :param focus_letter: Optional focus letter for future selective updates.
        :type focus_letter: Optional[Letter]
        :return: ``True`` if the branch remains feasible; ``False`` to prune.
        :rtype: bool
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
        """
        Update SBDS state after a branch is proven impossible.

        This should be called when the solver concludes that the current partial
        assignment cannot be extended to a solution (before undoing assignments).

        :param assigned: Partial assignment at failure time.
        :type assigned: Assignment
        :param focus_letter: If provided, SBDS only learns from orbits containing
                             this letter to limit growth.
        :type focus_letter: Optional[Letter]
        :return: ``None``.
        :rtype: None
        """
        self.sbds.on_failure(assigned, focus_letter=focus_letter)

    def mark_done(self, assigned: Assignment) -> None:
        """
        Mark the subtree rooted at ``assigned`` as fully explored for dominance pruning.

        This records the canonical form of ``assigned`` in the SBDD visited set,
        allowing symmetric states to be pruned later.

        :param assigned: Partial assignment whose subtree has been fully explored.
        :type assigned: Assignment
        :return: ``None``.
        :rtype: None
        """
        self.sbdd.mark_done(assigned)
