import numpy as np
from src.drift import monitor_drift


def test_monitor_drift_returns_psi_and_status():
    reference = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    current = np.array([12, 22, 32, 42, 52, 62, 72, 82, 92, 102])

    result = monitor_drift(reference, current)

    assert "PSI" in result
    assert "drift_status" in result
    assert result["PSI"] >= 0.0
    assert result["drift_status"] in {"Low drift", "Moderate drift", "High drift"}
