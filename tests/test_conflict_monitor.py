"""The conflict monitor must catch each kind of unsafe display (it is the last line of defence)."""

from __future__ import annotations

from signalsense.safety import ConflictMonitor, Signal

G, Y, R, F = Signal.GREEN, Signal.AMBER, Signal.RED, Signal.FLASH


def feed(seq, foes=None, links=None):
    mon = ConflictMonitor(n_phases=2, amber_s=3, all_red_s=2, min_green_s=5, link_foes=foes)
    found = []
    for i, sig in enumerate(seq):
        v = mon.check(sig, links[i] if links else None)
        if v:
            found.append(v.kind)
    return found


def legal_cycle():
    return [(G, R)] * 5 + [(Y, R)] * 3 + [(R, R)] * 2 + [(R, G)] * 5 + [(R, Y)] * 3 + [(R, R)] * 2 + [(G, R)] * 5


def test_legal_sequence_passes():
    assert feed(legal_cycle()) == []


def test_conflicting_greens_detected():
    assert "conflicting_right_of_way" in feed([(G, R)] * 5 + [(G, G)])


def test_missing_amber_detected():
    assert "missing_amber" in feed([(G, R)] * 6 + [(R, R)])


def test_short_amber_detected():
    assert "short_amber" in feed([(G, R)] * 6 + [(Y, R)] * 2 + [(R, R)] * 3)


def test_short_all_red_detected():
    assert "short_all_red" in feed([(G, R)] * 6 + [(Y, R)] * 3 + [(R, R)] * 1 + [(R, G)])


def test_short_green_detected():
    assert "short_green" in feed([(G, R)] * 3 + [(Y, R)] * 3)


def test_partial_flash_detected():
    assert "partial_flash" in feed([(F, R)])
    assert feed([(F, F)] * 4) == []


def test_link_level_foes_catch_a_wrong_mapping():
    # phases look fine (only phase 0 green) but the link string permits two geometric foes
    foes = [[False, True], [True, False]]
    assert "conflicting_links" in feed([(G, R)], foes=foes, links=["GG"])
    assert feed([(G, R)], foes=foes, links=["Gr"]) == []
