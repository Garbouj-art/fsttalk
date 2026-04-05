import time
import random
import threading
from datetime import datetime
from config import get_config
from database import save_reading, save_prediction
from ml_model import predict_fuel, predict_risk

cfg      = get_config()
sensors  = cfg["sensors"]
interval = cfg["system"]["update_interval_seconds"]

# ── Per-boat live state (starts from config GPS + full fuel/battery) ──────────
_state = {
    boat["boat_id"]: {
        "lat":     boat["start_lat"],
        "lon":     boat["start_lon"],
        "fuel":    random.uniform(60, 95),
        "battery": random.uniform(70, 100),
        "rpm":     random.randint(700, 1200),
        "cargo_weight": boat["cargo_weight"]
    }
    for boat in cfg["fleet"]
}

WEATHERS = ["clear", "cloudy", "storm", "rain", "windy"]


def _simulate_one(boat):
    """
    Generate one realistic sensor snapshot for a single boat.
    Only produces values for sensors enabled in config.json.
    Mutates the boat's running state (fuel drains, GPS drifts, etc.)
    """
    bid   = boat["boat_id"]
    state = _state[bid]

    # GPS drifts slightly each tick
    if sensors.get("gps"):
        state["lat"] += random.uniform(-0.002, 0.002)
        state["lon"] += random.uniform(-0.002, 0.002)

    # Fuel drains slowly (faster at high RPM)
    if sensors.get("fuel"):
        drain = random.uniform(0.05, 0.2) * (state["rpm"] / 1000)
        state["fuel"] = max(5, state["fuel"] - drain)

    # Battery charges from solar during day, drains at night
    if sensors.get("battery"):
        solar_charge = random.uniform(0, 2) if sensors.get("solar") else 0
        state["battery"] = min(100, max(10, state["battery"] + solar_charge - random.uniform(0.1, 0.5)))

    # RPM varies around current value
    if sensors.get("rpm"):
        state["rpm"] = int(min(1800, max(400, state["rpm"] + random.randint(-50, 50))))

    reading = {"boat_id": bid, "timestamp": datetime.utcnow()}

    if sensors.get("gps"):
        reading["latitude"]  = round(state["lat"], 6)
        reading["longitude"] = round(state["lon"], 6)
    else:
        reading["latitude"] = reading["longitude"] = None

    reading["fuel_level"]    = round(state["fuel"], 2)        if sensors.get("fuel")    else None
    reading["rpm"]           = state["rpm"]                   if sensors.get("rpm")     else None
    reading["speed"]         = round(random.uniform(3, 18), 1) if sensors.get("speed")  else None
    reading["tilt_angle"]    = round(random.uniform(0.1, 4.5), 2) if sensors.get("tilt") else None
    reading["wave_height"]   = round(random.uniform(0.2, 5.0), 2) if sensors.get("wave_height") else None
    reading["battery_level"] = round(state["battery"], 1)     if sensors.get("battery") else None
    reading["solar_output"]  = round(random.uniform(0, 350), 1) if sensors.get("solar") else None
    reading["weather"]       = random.choice(WEATHERS)         if sensors.get("weather") else None
    reading["water_temperature"] = round(random.uniform(18, 28), 1) if sensors.get("water_temperature") else None

    return reading


def _run_simulator():
    """
    Background loop: every N seconds simulate all boats,
    save readings to DB, run ML models, save predictions.
    """
    while True:
        for boat in cfg["fleet"]:
            try:
                reading = _simulate_one(boat)
                reading_id = save_reading(reading)

                # Run both ML models on the fresh reading
                fuel_pred, fuel_savings = predict_fuel(
                    reading.get("speed") or 10,
                    reading.get("rpm") or 1000,
                    reading.get("wave_height") or 1.5,
                    _state[boat["boat_id"]]["cargo_weight"]
                )
                risk_level, risk_label, risk_cause = predict_risk(
                    reading.get("tilt_angle") or 0,
                    reading.get("wave_height") or 0,
                    reading.get("rpm") or 1000,
                    reading.get("battery_level") or 80,
                    reading.get("fuel_level") or 50
                )

                save_prediction({
                    "reading_id": reading_id,
                    "boat_id": boat["boat_id"],
                    "timestamp": reading["timestamp"],
                    "predicted_fuel_consumption": fuel_pred,
                    "fuel_savings_percent": fuel_savings,
                    "risk_level": risk_level,
                    "risk_label": risk_label,
                    "risk_cause": risk_cause
                })

            except Exception as e:
                print(f"[Simulator] Error on {boat['boat_id']}: {e}")

        time.sleep(interval)


def start_simulator():
    """Start the simulator in a background daemon thread."""
    t = threading.Thread(target=_run_simulator, daemon=True)
    t.start()
    print(f"[Simulator] Started — updating every {interval}s")
