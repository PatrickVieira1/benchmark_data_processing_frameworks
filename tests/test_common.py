from benchmark.common import STATE_ABBREVIATIONS


def test_all_states_mapped():
    assert len(STATE_ABBREVIATIONS) == 27


def test_abbreviations_are_two_letters():
    assert all(len(abbr) == 2 and abbr.isupper() for abbr in STATE_ABBREVIATIONS.values())


def test_known_states():
    assert STATE_ABBREVIATIONS['São Paulo'] == 'SP'
    assert STATE_ABBREVIATIONS['Paraná'] == 'PR'
