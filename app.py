from flask import Flask, jsonify, request
from flask_cors import CORS
from config import get_config
from database import (init_db, get_history, get_fleet, get_stats,
                      get_all_sos, save_sos, resolve_sos, Session,
                      SensorReading, MLPrediction)
from simulator import start_simulator

cfg = get_config()
app = Flask(__name__)
CORS(app)  # Allow the HTML dashboard to call this API from any origin


# ── Startup: init DB + start background simulator ────────────────────────────
init_db()
start_simulator()


# ── Helper: get latest reading + prediction for a boat ───────────────────────
def _get_latest(boat_id):
    """Fetch the most recent sensor row + its ML prediction for one boat."""
    session = Session()
    reading = (session.query(SensorReading)
               .filter_by(boat_id=boat_id)
               .order_by(SensorReading.timestamp.desc())
               .first())
    if not reading:
        session.close()
        return None

    pred = (session.query(MLPrediction)
            .filter_by(reading_id=reading.id)
            .first())

    result = {
        "boat_id":           boat_id,
        "timestamp":         str(reading.timestamp),
        "latitude":          reading.latitude,
        "longitude":         reading.longitude,
        "fuel_level":        reading.fuel_level,
        "rpm":               reading.rpm,
        "speed":             reading.speed,
        "tilt_angle":        reading.tilt_angle,
        "wave_height":       reading.wave_height,
        "battery_level":     reading.battery_level,
        "solar_output":      reading.solar_output,
        "weather":           reading.weather,
        "water_temperature": reading.water_temperature,
        "predicted_fuel_consumption": pred.predicted_fuel_consumption if pred else None,
        "fuel_savings_percent":       pred.fuel_savings_percent       if pred else None,
        "risk_level":                 pred.risk_level                 if pred else 0,
        "risk_label":                 pred.risk_label                 if pred else "Safe",
        "risk_cause":                 pred.risk_cause                 if pred else "No data yet"
    }
    session.close()
    return result


# ════════════════════════════════════════════════════════════════
# ENDPOINTS
# ════════════════════════════════════════════════════════════════

@app.route("/api/data/<boat_id>")
def get_data(boat_id):
    """Return the latest sensor reading + ML prediction for one boat."""
    data = _get_latest(boat_id)
    if not data:
        return jsonify({"error": "No data yet for this boat"}), 404
    return jsonify(data)


@app.route("/api/history/<boat_id>")
def get_boat_history(boat_id):
    """Return last N sensor readings. Use ?limit=30 to control count."""
    limit = int(request.args.get("limit", 30))
    return jsonify(get_history(boat_id, limit))


@app.route("/api/fleet")
def get_fleet_status():
    """Return all boats with their latest sensor snapshot."""
    boats = get_fleet()
    for boat in boats:
        latest = _get_latest(boat["boat_id"])
        if latest:
            boat.update({
                "speed":       latest.get("speed"),
                "fuel_level":  latest.get("fuel_level"),
                "latitude":    latest.get("latitude"),
                "longitude":   latest.get("longitude"),
                "risk_level":  latest.get("risk_level", 0),
                "risk_label":  latest.get("risk_label", "Safe"),
                "risk_cause":  latest.get("risk_cause", "")
            })
    return jsonify(boats)


@app.route("/api/stats/<boat_id>")
def get_boat_stats(boat_id):
    """Return aggregate statistics for one boat."""
    return jsonify(get_stats(boat_id))


@app.route("/api/config")
def get_config_endpoint():
    """Return the current config — useful for judges to see system setup."""
    return jsonify(cfg)


@app.route("/api/sos", methods=["GET"])
def list_sos():
    """Return all SOS alerts."""
    return jsonify(get_all_sos())


@app.route("/api/sos", methods=["POST"])
def create_sos():
    """Create a new SOS alert broadcast to ALL boats. Body: {boat_id, message}"""
    body = request.get_json()
    if not body or "boat_id" not in body:
        return jsonify({"error": "boat_id required"}), 400

    message = body.get("message", "SOS — help needed")
    sender  = body["boat_id"]
    created = []

    # Broadcast to every boat in the fleet
    for boat in cfg["fleet"]:
        latest = _get_latest(boat["boat_id"]) or {}
        sos_id = save_sos({
            "boat_id":   boat["boat_id"],
            "latitude":  latest.get("latitude", 0),
            "longitude": latest.get("longitude", 0),
            "message":   f"[From {sender}] {message}",
            "status":    "active"
        })
        created.append({"boat_id": boat["boat_id"], "sos_id": sos_id})

    return jsonify({"broadcast": True, "sender": sender, "alerts_created": created}), 201


@app.route("/api/sos/<int:sos_id>/resolve", methods=["PUT"])
def resolve_sos_alert(sos_id):
    """Mark a SOS alert as resolved."""
    resolve_sos(sos_id)
    return jsonify({"sos_id": sos_id, "status": "resolved"})


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(port=cfg["system"]["port"], debug=cfg["system"]["debug"])
