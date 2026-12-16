"""Unit tests for weather.py Open-Meteo dispersion and compass helpers."""

import weather


def test_compass_direction():
    assert weather.compass_direction(0) == "N"
    assert weather.compass_direction(90) == "E"
    assert weather.compass_direction(180) == "S"
    assert weather.compass_direction(270) == "W"
    assert weather.compass_direction(45) == "NE"


def test_assess_dispersion_risk_levels():
    stagnant = weather.assess_dispersion_risk(3.2, 82.0, 0.0)
    assert stagnant["level"] == "High Stagnation Risk"

    moderate = weather.assess_dispersion_risk(8.5, 55.0, 0.0)
    assert moderate["level"] == "Moderate Dispersion"

    good_wind = weather.assess_dispersion_risk(15.0, 50.0, 0.0)
    assert good_wind["level"] == "Good Dispersion"

    rain = weather.assess_dispersion_risk(2.0, 90.0, 1.8)
    assert rain["level"] == "Washout / Good Dispersion"
