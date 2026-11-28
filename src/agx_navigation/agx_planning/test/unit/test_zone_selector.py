from agx_planning.runtime_corrector.tvlqg import ScenarioConfig, ZoneSelector, parse_zones


def test_parse_zones():
    assert parse_zones("-1.5@2@0.5/3@4@1") == [(-1.5, 2.0, 0.5), (3.0, 4.0, 1.0)]
    assert parse_zones("") == []


def test_delay_and_cancel():
    s = ZoneSelector(ScenarioConfig(enabled=True, zones="0@0@1", k_inside=-0.3, k_outside=-0.1, delay_s=0.5))
    assert s.k == -0.1
    assert not s.update(0.0, 0.5, 0.0)      # enters, pending until 0.5
    assert not s.update(0.4, 0.5, 0.0)
    assert s.update(0.5, 0.5, 0.0) and s.k == -0.3
    assert not s.update(0.6, 2.0, 0.0)      # leaves at 0.6
    assert not s.update(0.9, 0.0, 0.0)      # back inside before 1.1: cancelled
    assert not s.update(1.5, 0.0, 0.0) and s.k == -0.3


def test_zero_delay():
    s = ZoneSelector(ScenarioConfig(enabled=True, zones="0@0@1", k_inside=-0.3, k_outside=-0.1))
    assert s.update(0.0, 0.0, 0.0) and s.k == -0.3
