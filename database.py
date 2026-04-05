from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime
from config import get_config

cfg = get_config()

# Create engine using DB name from config
engine = create_engine(f"sqlite:///{cfg['database']['name']}", connect_args={"check_same_thread": False})
Session = sessionmaker(bind=engine)
Base = declarative_base()


# ── TABLE 1: Raw sensor readings ──────────────────────────────────────────────
class SensorReading(Base):
    __tablename__ = "sensor_readings"
    id               = Column(Integer, primary_key=True, autoincrement=True)
    boat_id          = Column(String)
    timestamp        = Column(DateTime, default=datetime.utcnow)
    latitude         = Column(Float)
    longitude        = Column(Float)
    fuel_level       = Column(Float)
    rpm              = Column(Integer)
    speed            = Column(Float)
    tilt_angle       = Column(Float)
    wave_height      = Column(Float)
    battery_level    = Column(Float)
    solar_output     = Column(Float)
    weather          = Column(String)
    water_temperature= Column(Float)


# ── TABLE 2: ML predictions linked to each reading ───────────────────────────
class MLPrediction(Base):
    __tablename__ = "ml_predictions"
    id                        = Column(Integer, primary_key=True, autoincrement=True)
    reading_id                = Column(Integer, ForeignKey("sensor_readings.id"))
    boat_id                   = Column(String)
    timestamp                 = Column(DateTime, default=datetime.utcnow)
    predicted_fuel_consumption= Column(Float)
    fuel_savings_percent      = Column(Float)
    risk_level                = Column(Integer)
    risk_label                = Column(String)
    risk_cause                = Column(String)


# ── TABLE 3: SOS alerts ───────────────────────────────────────────────────────
class SOSAlert(Base):
    __tablename__ = "sos_alerts"
    id        = Column(Integer, primary_key=True, autoincrement=True)
    boat_id   = Column(String)
    timestamp = Column(DateTime, default=datetime.utcnow)
    latitude  = Column(Float)
    longitude = Column(Float)
    message   = Column(String)
    status    = Column(String, default="active")


# ── TABLE 4: Fleet registry ───────────────────────────────────────────────────
class Fleet(Base):
    __tablename__ = "fleet"
    id               = Column(Integer, primary_key=True, autoincrement=True)
    boat_id          = Column(String, unique=True)
    boat_name        = Column(String)
    cargo_weight     = Column(Float)
    last_seen        = Column(DateTime, default=datetime.utcnow)
    total_fuel_saved = Column(Float, default=0.0)


# ── Init: create tables and seed fleet from config ───────────────────────────
def init_db():
    """Create all tables. Insert boats from config if not already present."""
    Base.metadata.create_all(engine)
    session = Session()
    for boat in cfg["fleet"]:
        exists = session.query(Fleet).filter_by(boat_id=boat["boat_id"]).first()
        if not exists:
            session.add(Fleet(
                boat_id=boat["boat_id"],
                boat_name=boat["boat_name"],
                cargo_weight=boat["cargo_weight"]
            ))
    session.commit()
    session.close()


# ── Save a new sensor reading, return its id ─────────────────────────────────
def save_reading(data):
    """Insert one sensor reading row. Returns the new row id."""
    session = Session()
    row = SensorReading(**data)
    session.add(row)
    session.commit()
    row_id = row.id
    # Update fleet last_seen
    session.query(Fleet).filter_by(boat_id=data["boat_id"]).update({"last_seen": datetime.utcnow()})
    session.commit()
    session.close()
    return row_id


# ── Save an ML prediction linked to a reading ────────────────────────────────
def save_prediction(data):
    """Insert one ML prediction row linked to a sensor reading."""
    session = Session()
    row = MLPrediction(**data)
    session.add(row)
    # Add fuel saved to fleet total
    session.query(Fleet).filter_by(boat_id=data.get("boat_id", "")).update(
        {"total_fuel_saved": Fleet.total_fuel_saved + data.get("fuel_savings_percent", 0)}
    )
    session.commit()
    session.close()


# ── Get last N readings for a boat ───────────────────────────────────────────
def get_history(boat_id, limit=30):
    """Return last N sensor readings for a given boat as list of dicts."""
    session = Session()
    rows = (session.query(SensorReading)
            .filter_by(boat_id=boat_id)
            .order_by(SensorReading.timestamp.desc())
            .limit(limit).all())
    result = [{
        "timestamp": str(r.timestamp), "fuel_level": r.fuel_level,
        "speed": r.speed, "tilt_angle": r.tilt_angle,
        "wave_height": r.wave_height, "battery_level": r.battery_level,
        "rpm": r.rpm, "solar_output": r.solar_output,
        "water_temperature": r.water_temperature, "weather": r.weather,
        "latitude": r.latitude, "longitude": r.longitude
    } for r in rows]
    session.close()
    return result


# ── Get all SOS alerts ────────────────────────────────────────────────────────
def get_all_sos():
    """Return all SOS alerts ordered by newest first."""
    session = Session()
    rows = session.query(SOSAlert).order_by(SOSAlert.timestamp.desc()).all()
    result = [{
        "id": r.id, "boat_id": r.boat_id, "timestamp": str(r.timestamp),
        "latitude": r.latitude, "longitude": r.longitude,
        "message": r.message, "status": r.status
    } for r in rows]
    session.close()
    return result


# ── Save a new SOS alert ──────────────────────────────────────────────────────
def save_sos(data):
    """Insert a new SOS alert row."""
    session = Session()
    row = SOSAlert(**data)
    session.add(row)
    session.commit()
    sos_id = row.id
    session.close()
    return sos_id


# ── Resolve a SOS alert ───────────────────────────────────────────────────────
def resolve_sos(sos_id):
    """Mark a SOS alert as resolved."""
    session = Session()
    session.query(SOSAlert).filter_by(id=sos_id).update({"status": "resolved"})
    session.commit()
    session.close()


# ── Get all boats from fleet table ────────────────────────────────────────────
def get_fleet():
    """Return all boats with their latest status."""
    session = Session()
    rows = session.query(Fleet).all()
    result = [{
        "boat_id": r.boat_id, "boat_name": r.boat_name,
        "cargo_weight": r.cargo_weight, "last_seen": str(r.last_seen),
        "total_fuel_saved": r.total_fuel_saved
    } for r in rows]
    session.close()
    return result


# ── Get stats for one boat ────────────────────────────────────────────────────
def get_stats(boat_id):
    """Return aggregate stats: total readings, avg fuel saved, risk counts."""
    session = Session()
    total = session.query(SensorReading).filter_by(boat_id=boat_id).count()
    preds = session.query(MLPrediction).join(
        SensorReading, MLPrediction.reading_id == SensorReading.id
    ).filter(SensorReading.boat_id == boat_id).all()

    avg_saved = round(sum(p.fuel_savings_percent or 0 for p in preds) / len(preds), 2) if preds else 0
    risk_counts = {0: 0, 1: 0, 2: 0}
    for p in preds:
        risk_counts[p.risk_level] = risk_counts.get(p.risk_level, 0) + 1

    session.close()
    return {
        "total_readings": total,
        "avg_fuel_saved": avg_saved,
        "risk_counts": {"safe": risk_counts[0], "warning": risk_counts[1], "danger": risk_counts[2]}
    }
