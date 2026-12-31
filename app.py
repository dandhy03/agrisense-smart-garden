"""
AgriSense – IoT Smart Garden  ·  Flask REST API Server
=======================================================
Backend utama yang menangani:
  • Koneksi & CRUD ke MySQL (sensor_logs)
  • Machine Learning engine (DecisionTreeClassifier)
  • Upload CSV & retrain model
  • Endpoint telemetri ESP32 (Cirkit Designer & Hardware), dashboard, kontrol, & ekspor CSV
"""

import os, io, csv, math, datetime
from flask import (
    Flask, request, jsonify, render_template,
    send_file
)
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import mysql.connector
from mysql.connector import Error as MySQLError
import certifi

# ═══════════════════════════════════════════════════════════
# KONFIGURASI
# ═══════════════════════════════════════════════════════════
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "agrisense-secret-key-2026")

MYSQL_CONFIG = {
    "host":     os.environ.get("MYSQL_HOST", "localhost"),
    "port":     int(os.environ.get("MYSQL_PORT", 3306)),
    "user":     os.environ.get("MYSQL_USER", "root"),
    "password": os.environ.get("MYSQL_PASSWORD", ""),
    "database": os.environ.get("MYSQL_DB", "agrisense_db"),
}

if os.environ.get("MYSQL_SSL", "false").lower() == "true":
    MYSQL_CONFIG["ssl_ca"] = certifi.where()
    MYSQL_CONFIG["ssl_verify_cert"] = True

DATASET_PATH  = os.path.join(os.path.dirname(__file__), "dataset_latihan.csv")
IS_VERCEL     = os.environ.get("VERCEL") == "1"
UPLOAD_FOLDER = "/tmp/uploads" if IS_VERCEL else os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

TANK_CAPACITY_ML   = 3000   # ml
CYCLE_VOLUME_ML    = 500    # ml per siklus
WATER_LEVEL_SAFETY = 15.0   # % – batas Anti-Dry Run

# ═══════════════════════════════════════════════════════════
# CORS HEADER (Wajib agar request dari Cirkit Designer lancar)
# ═══════════════════════════════════════════════════════════
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

# ═══════════════════════════════════════════════════════════
# STATE GLOBAL (in-memory)
# ═══════════════════════════════════════════════════════════
ml_model       = None          # DecisionTreeClassifier instance
ml_accuracy    = 0.0           # skor akurasi terakhir
current_mode   = "AUTO"        # AUTO | MANUAL
manual_pump    = "OFF"         # status tombol manual terakhir
latest_data    = {             # cache data sensor terbaru
    "soil_moisture": 0.0,
    "temperature":   0.0,
    "water_level":   0.0,
    "ml_decision":   0,
    "pump_status":   "OFF",
    "mode":          "AUTO",
    "timestamp":     None,
}

# ═══════════════════════════════════════════════════════════
# KONEKSI MYSQL – helper
# ═══════════════════════════════════════════════════════════
def get_db():
    """Buat koneksi baru ke MySQL."""
    try:
        conn = mysql.connector.connect(**MYSQL_CONFIG)
        return conn
    except MySQLError as e:
        print(f"[MySQL ERROR] {e}")
        return None

# ═══════════════════════════════════════════════════════════
# MACHINE LEARNING ENGINE
# ═══════════════════════════════════════════════════════════
def train_model(csv_path: str = None):
    """Latih DecisionTreeClassifier dari file CSV."""
    global ml_model, ml_accuracy

    path = csv_path or DATASET_PATH
    if not os.path.isfile(path):
        print(f"[ML] Dataset tidak ditemukan: {path}")
        return False

    try:
        df = pd.read_csv(path)
        required = {"soil_moisture", "temperature", "label_siram"}
        if not required.issubset(df.columns):
            print(f"[ML] Kolom tidak lengkap. Dibutuhkan: {required}")
            return False

        X = df[["soil_moisture", "temperature"]]
        y = df["label_siram"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = DecisionTreeClassifier(random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        ml_model    = model
        ml_accuracy = round(acc * 100, 2)
        print(f"[ML] Model berhasil dilatih  ·  Akurasi: {ml_accuracy}%  ·  Dataset: {len(df)} baris")
        return True

    except Exception as e:
        print(f"[ML] Gagal melatih model: {e}")
        return False


def predict_siram(soil_moisture: float, temperature: float) -> int:
    """Prediksi kebutuhan siram (0 / 1) tanpa warning feature names."""
    if ml_model is None:
        return 0
    fitur = pd.DataFrame(
        [[soil_moisture, temperature]],
        columns=["soil_moisture", "temperature"]
    )
    result = ml_model.predict(fitur)
    return int(result[0])

# ═══════════════════════════════════════════════════════════
# ROUTES – WEB DASHBOARD
# ═══════════════════════════════════════════════════════════
@app.route("/")
def index():
    return render_template("index.html")

# ═══════════════════════════════════════════════════════════
# API – TELEMETRI ESP32 (CIRKIT DESIGNER / HARDWARE)
# ═══════════════════════════════════════════════════════════
@app.route("/api/sensor", methods=["POST", "OPTIONS"])
def api_sensor():
    """Menerima data sensor dari ESP32, jalankan ML, simpan ke MySQL."""
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"}), 200

    global latest_data, current_mode, manual_pump

    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Payload JSON tidak valid"}), 400

    soil  = float(data.get("soil_moisture", 0))
    temp  = float(data.get("temperature", 0))
    water = float(data.get("water_level", 0))

    # Prediksi ML
    decision = predict_siram(soil, temp)

    # Tentukan status pompa
    if water <= WATER_LEVEL_SAFETY:
        # Anti-Dry Run – paksa OFF
        pump = "OFF"
    elif current_mode == "AUTO":
        pump = "ON" if decision == 1 else "OFF"
    else:
        # MANUAL – ikuti tombol dashboard
        pump = manual_pump

    now = datetime.datetime.now()

    # Simpan ke MySQL
    conn = get_db()
    if conn:
        try:
            cur = conn.cursor()
            cur.execute(
                """INSERT INTO sensor_logs
                   (timestamp, soil_moisture, temperature, water_level,
                    mode, ml_decision, pump_status)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (now, soil, temp, water, current_mode, decision, pump),
            )
            conn.commit()
        except MySQLError as e:
            print(f"[DB] Insert gagal: {e}")
        finally:
            conn.close()

    # Update cache
    latest_data = {
        "soil_moisture": soil,
        "temperature":   temp,
        "water_level":   water,
        "ml_decision":   decision,
        "pump_status":   pump,
        "mode":          current_mode,
        "timestamp":     now.strftime("%Y-%m-%d %H:%M:%S"),
    }

    return jsonify({
        "pump": pump,
        "mode": current_mode,
        "ml_decision": decision
    })

# ═══════════════════════════════════════════════════════════
# API – DASHBOARD STATUS
# ═══════════════════════════════════════════════════════════
@app.route("/api/status", methods=["GET"])
def api_status():
    """Kirim status terkini ke frontend dashboard."""
    water = latest_data["water_level"]
    volume = water / 100.0 * TANK_CAPACITY_ML
    remaining_cycles = math.floor(volume / CYCLE_VOLUME_ML)

    return jsonify({
        **latest_data,
        "ml_accuracy":       ml_accuracy,
        "tank_capacity_ml":  TANK_CAPACITY_ML,
        "cycle_volume_ml":   CYCLE_VOLUME_ML,
        "remaining_cycles":  remaining_cycles,
        "anti_dry_run":      water <= WATER_LEVEL_SAFETY,
    })

# ═══════════════════════════════════════════════════════════
# API – RIWAYAT (MySQL)
# ═══════════════════════════════════════════════════════════
@app.route("/api/history", methods=["GET"])
def api_history():
    """Ambil 15 data terakhir dari sensor_logs."""
    conn = get_db()
    if not conn:
        return jsonify([])

    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(
            "SELECT * FROM sensor_logs ORDER BY id DESC LIMIT 15"
        )
        rows = cur.fetchall()
        for r in rows:
            if isinstance(r.get("timestamp"), datetime.datetime):
                r["timestamp"] = r["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
        return jsonify(rows)
    except MySQLError as e:
        print(f"[DB] Query gagal: {e}")
        return jsonify([])
    finally:
        conn.close()

# ═══════════════════════════════════════════════════════════
# API – KONTROL (Mode & Pompa)
# ═══════════════════════════════════════════════════════════
@app.route("/api/control", methods=["POST"])
def api_control():
    """Terima perintah kontrol dari dashboard."""
    global current_mode, manual_pump

    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Payload JSON tidak valid"}), 400

    cmd = data.get("command", "").upper()

    if cmd == "AUTO":
        current_mode = "AUTO"
        # Langsung hitung ulang status pompa berdasarkan data terakhir
        if latest_data["water_level"] <= WATER_LEVEL_SAFETY:
            latest_data["pump_status"] = "OFF"
        else:
            latest_data["pump_status"] = "ON" if latest_data["ml_decision"] == 1 else "OFF"
    elif cmd == "MANUAL":
        current_mode = "MANUAL"
        latest_data["pump_status"] = manual_pump
    elif cmd in ("ON", "OFF"):
        if current_mode != "MANUAL":
            return jsonify({"error": "Tombol ON/OFF hanya tersedia di Mode Manual"}), 403
        manual_pump = cmd
        latest_data["pump_status"] = cmd
    else:
        return jsonify({"error": f"Perintah tidak dikenal: {cmd}"}), 400

    latest_data["mode"] = current_mode
    return jsonify({"mode": current_mode, "pump": latest_data["pump_status"]})

# ═══════════════════════════════════════════════════════════
# API – UPLOAD CSV & RETRAIN
# ═══════════════════════════════════════════════════════════
@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    """Upload CSV baru dan latih ulang model ML."""
    if "file" not in request.files:
        return jsonify({"error": "Tidak ada file yang diunggah"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Nama file kosong"}), 400
    if not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Hanya file CSV yang diterima"}), 400

    save_path = os.path.join(UPLOAD_FOLDER, "uploaded_dataset.csv")
    file.save(save_path)

    success = train_model(save_path)
    if success:
        return jsonify({
            "message": "Model berhasil dilatih ulang!",
            "accuracy": ml_accuracy,
        })
    else:
        return jsonify({"error": "Gagal melatih model. Periksa format CSV."}), 400

# ═══════════════════════════════════════════════════════════
# EKSPOR LAPORAN CSV / EXCEL
# ═══════════════════════════════════════════════════════════
@app.route("/download-csv", methods=["GET"])
def download_csv():
    """Ekspor seluruh riwayat sensor_logs ke file CSV (Excel-friendly)."""
    conn = get_db()
    if not conn:
        return jsonify({"error": "Koneksi database gagal"}), 500

    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT * FROM sensor_logs ORDER BY id ASC")
        rows = cur.fetchall()

        output = io.StringIO()
        output.write('\ufeff')

        if rows:
            fieldnames = rows[0].keys()
            writer = csv.DictWriter(output, fieldnames=fieldnames, delimiter=';')
            writer.writeheader()
            for r in rows:
                if isinstance(r.get("timestamp"), datetime.datetime):
                    r["timestamp"] = r["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
                writer.writerow(r)

        mem = io.BytesIO(output.getvalue().encode("utf-8-sig"))
        mem.seek(0)

        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"agrisense_report_{timestamp_str}.csv"

        return send_file(
            mem,
            mimetype="text/csv; charset=utf-8-sig",
            as_attachment=True,
            download_name=filename,
        )
    except MySQLError as e:
        print(f"[DB] Ekspor gagal: {e}")
        return jsonify({"error": "Gagal mengekspor data"}), 500
    finally:
        conn.close()

# ═══════════════════════════════════════════════════════════
# STARTUP
# ═══════════════════════════════════════════════════════════
train_model()

if __name__ == "__main__":
    print("=" * 60)
    print(" 🌱 AgriSense – IoT Smart Garden Server")
    print("=" * 60)
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG", "false").lower() == "true",
    )