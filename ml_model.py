import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from config import get_config

cfg = get_config()
thresholds = cfg["thresholds"]
n_samples   = cfg["ml"]["training_samples"]


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 1 — Fuel Consumption Predictor (Regression)
# Predicts how much fuel the boat burns per hour based on conditions
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_fuel_training_data(n):
    """
    Generate synthetic training data for fuel prediction.
    Features: speed, rpm, wave_height, cargo_weight
    Target:   fuel_consumption_per_hour (liters)
    Logic:    higher speed + rpm + waves + heavy cargo = more fuel burned
    """
    np.random.seed(42)
    speed        = np.random.uniform(2, 20, n)
    rpm          = np.random.uniform(400, 1800, n)
    wave_height  = np.random.uniform(0.1, 5.0, n)
    cargo_weight = np.random.uniform(500, 5000, n)

    # Realistic formula: fuel increases with all 4 features
    fuel = (
        0.8 * speed +
        0.003 * rpm +
        1.5 * wave_height +
        0.002 * cargo_weight +
        np.random.normal(0, 0.5, n)   # small noise
    )
    X = np.column_stack([speed, rpm, wave_height, cargo_weight])
    y = np.clip(fuel, 1, 60)
    return X, y


# Train fuel model at import time
_X_fuel, _y_fuel = _generate_fuel_training_data(n_samples)
fuel_model = RandomForestRegressor(n_estimators=50, random_state=42)
fuel_model.fit(_X_fuel, _y_fuel)

# Baseline: what fuel consumption looks like at average conditions
_baseline_fuel = fuel_model.predict([[10, 1000, 1.5, 2000]])[0]


def predict_fuel(speed, rpm, wave_height, cargo_weight):
    """
    Predict fuel consumption per hour and calculate how much is saved
    compared to a baseline (average conditions).
    Returns: predicted_consumption (float), fuel_savings_percent (float)
    """
    X = np.array([[speed, rpm, wave_height, cargo_weight]])
    predicted = round(float(fuel_model.predict(X)[0]), 2)
    savings   = round(max(0, (_baseline_fuel - predicted) / _baseline_fuel * 100), 1)
    return predicted, savings


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 2 — Risk Detector (Classification)
# Classifies current boat conditions as: 0=Safe, 1=Warning, 2=Danger
# ═══════════════════════════════════════════════════════════════════════════════

def _label_risk(tilt, wave, fuel, battery, rpm):
    """
    Rule-based labelling using thresholds from config.json.
    Used to generate training labels — no hardcoded numbers here.
    """
    if (tilt  > thresholds["tilt_danger"]  or
        wave  > thresholds["wave_danger"]  or
        fuel  < thresholds["fuel_danger"]  or
        battery < 10):
        return 2  # DANGER

    if (tilt  > thresholds["tilt_warning"] or
        wave  > thresholds["wave_warning"] or
        fuel  < thresholds["fuel_warning"] or
        battery < 20):
        return 1  # WARNING

    return 0  # SAFE


def _generate_risk_training_data(n):
    """
    Generate synthetic training data for risk classification.
    Features: tilt_angle, wave_height, rpm, battery_level, fuel_level
    Target:   risk_level (0/1/2)
    """
    np.random.seed(99)
    tilt    = np.random.uniform(0, 6, n)
    wave    = np.random.uniform(0, 6, n)
    rpm     = np.random.uniform(200, 2000, n)
    battery = np.random.uniform(5, 100, n)
    fuel    = np.random.uniform(5, 100, n)

    labels = np.array([_label_risk(tilt[i], wave[i], fuel[i], battery[i], rpm[i]) for i in range(n)])
    X = np.column_stack([tilt, wave, rpm, battery, fuel])
    return X, labels


# Train risk model at import time
_X_risk, _y_risk = _generate_risk_training_data(n_samples)
risk_model = RandomForestClassifier(n_estimators=50, random_state=42)
risk_model.fit(_X_risk, _y_risk)

RISK_LABELS = {0: "Safe", 1: "Warning", 2: "Danger"}


def predict_risk(tilt_angle, wave_height, rpm, battery_level, fuel_level):
    """
    Classify current boat risk level.
    Also explains WHY the risk was triggered (risk_cause).
    Returns: risk_level (int), risk_label (str), risk_cause (str)
    """
    X = np.array([[tilt_angle, wave_height, rpm, battery_level, fuel_level]])
    risk_level = int(risk_model.predict(X)[0])
    risk_label = RISK_LABELS[risk_level]

    # Build a human-readable cause string
    causes = []
    if tilt_angle  > thresholds["tilt_danger"]:   causes.append(f"Critical tilt {tilt_angle:.1f}°")
    elif tilt_angle > thresholds["tilt_warning"]:  causes.append(f"High tilt {tilt_angle:.1f}°")
    if wave_height  > thresholds["wave_danger"]:   causes.append(f"Dangerous waves {wave_height:.1f}m")
    elif wave_height > thresholds["wave_warning"]: causes.append(f"High waves {wave_height:.1f}m")
    if fuel_level   < thresholds["fuel_danger"]:   causes.append(f"Critical fuel {fuel_level:.1f}%")
    elif fuel_level  < thresholds["fuel_warning"]: causes.append(f"Low fuel {fuel_level:.1f}%")
    if battery_level < 10:  causes.append(f"Critical battery {battery_level:.1f}%")
    elif battery_level < 20: causes.append(f"Low battery {battery_level:.1f}%")

    risk_cause = ", ".join(causes) if causes else "All systems normal"
    return risk_level, risk_label, risk_cause
