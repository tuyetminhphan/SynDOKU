import pytest

from partialunk.symmetry import species_orbit


def test_networkx_orbits_find_medium_pair_classes():
    pytest.importorskip("networkx")
    medium = [
        "AJ>>N", "AK>>AF", "A+AK>>AE", "AE+AJ>>W", "A+AJ>>M",
        "AB+AI>>O", "AC+AJ>>U", "AB+AK>>Z", "AF+AI>>S", "AB+AJ>>H",
        "AD+AI>>Q", "AE+AI>>E", "AE+AJ>>K", "A+AJ>>Y", "AI>>AD",
        "AE>>AJ", "AE+AI>>R", "AF+AJ>>L", "AD>>AI", "AC+AI>>P",
        "AC>>AH", "A+AI>>X", "A+AI>>G", "AE+AK>>AC", "AI>>M",
        "AD+AJ>>J", "AF+AJ>>X", "AD+AI>>D", "AJ>>AE", "AC+AJ>>I",
        "AF+AK>>AD", "AB+AJ>>T", "AB+AI>>B", "AC+AI>>C", "AF+AI>>F",
        "AB>>AG", "AC+AK>>AA", "AD+AK>>AB", "AD+AJ>>V", "AF>>AK",
    ]
    orbits = species_orbit(medium, include_singletons=True, backend="networkx")
    frozen = {frozenset(o) for o in orbits}
    assert frozenset({"K", "W"}) in frozen
    assert frozenset({"B", "O"}) in frozen
    assert frozenset({"C", "P"}) in frozen
