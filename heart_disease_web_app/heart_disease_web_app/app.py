import os
import sqlite3
import pickle
from datetime import datetime
from functools import wraps

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai import errors as genai_errors

load_dotenv()

from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "heart_app.db")
MODEL_PATH = os.path.join(APP_DIR, "svm_heart_disease_model.pkl")

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "change-this-secret-key-before-deployment")

# The API key is read only on the server from the environment; never send it to the browser.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")

# The model was saved with scikit-learn 1.6.1. Install the pinned requirements.txt
# before running this app. Only load pickle files you trust.
with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)

# These fields match the standard 918-row Heart Disease dataset used in the project.
FIELDS = [
    ("Age", "Age", "number", 1, 100, 50),
    ("Sex", "Sex", "select", None, None, ["M", "F"]),
    ("ChestPainType", "Chest Pain Type", "select", None, None, ["TA", "ATA", "NAP", "ASY"]),
    ("RestingBP", "Resting Blood Pressure (mm Hg)", "number", 0, 300, 120),
    ("Cholesterol", "Cholesterol (mmol/dL as recorded in dataset)", "number", 0, 700, 200),
    ("FastingBS", "Fasting Blood Sugar", "select", None, None, ["0", "1"]),
    ("RestingECG", "Resting ECG", "select", None, None, ["Normal", "ST", "LVH"]),
    ("MaxHR", "Maximum Heart Rate", "number", 40, 250, 150),
    ("ExerciseAngina", "Exercise-Induced Angina", "select", None, None, ["N", "Y"]),
    ("Oldpeak", "Oldpeak", "number", -5, 10, 0.0),
    ("ST_Slope", "ST Slope", "select", None, None, ["Up", "Flat", "Down"]),
]


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                inputs_json TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                probability REAL NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)


init_db()


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


@app.context_processor
def inject_user():
    return {"current_user": session.get("user_name")}


@app.route("/")
def index():
    if session.get("user_id"):
        return redirect(url_for("dashboard"))
    return redirect(url_for("signup"))


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not name or not email or len(password) < 8:
            flash("Enter your name and email, and use a password with at least 8 characters.", "danger")
            return render_template("signup.html")
        try:
            with get_db() as conn:
                cur = conn.execute(
                    "INSERT INTO users(name,email,password_hash,created_at) VALUES(?,?,?,?)",
                    (name, email, generate_password_hash(password), datetime.now().isoformat(timespec="seconds"))
                )
                user_id = cur.lastrowid
            session.clear()
            session["user_id"] = user_id
            session["user_name"] = name
            return redirect(url_for("dashboard"))
        except sqlite3.IntegrityError:
            flash("An account with this email already exists. Please log in.", "warning")
    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        with get_db() as conn:
            user = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            return redirect(url_for("dashboard"))
        flash("Incorrect email or password.", "danger")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM predictions WHERE user_id=? ORDER BY id DESC LIMIT 8",
            (session["user_id"],)
        ).fetchall()
        total = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE user_id=?", (session["user_id"],)
        ).fetchone()[0]
        positive = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE user_id=? AND prediction=1",
            (session["user_id"],)
        ).fetchone()[0]
    return render_template("dashboard.html", fields=FIELDS, recent=rows, total=total, positive=positive)


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    values = {}
    try:
        for key, label, kind, minimum, maximum, options in FIELDS:
            raw = request.form.get(key, "")
            if kind == "number":
                if raw == "":
                    raise ValueError(f"{label} is required.")
                value = float(raw) if key == "Oldpeak" else int(raw)
                if value < minimum or value > maximum:
                    raise ValueError(f"{label} must be between {minimum} and {maximum}.")
                values[key] = value
            else:
                if raw not in options:
                    raise ValueError(f"Please select a valid value for {label}.")
                values[key] = int(raw) if key == "FastingBS" else raw

        # Keep the original feature names and order expected by the saved pipeline.
        patient = pd.DataFrame([values], columns=[field[0] for field in FIELDS])
        prediction = int(model.predict(patient)[0])
        probabilities = model.predict_proba(patient)[0]
        positive_probability = float(probabilities[1])

        with get_db() as conn:
            conn.execute(
                """INSERT INTO predictions(user_id,created_at,inputs_json,prediction,probability)
                   VALUES(?,?,?,?,?)""",
                (session["user_id"], datetime.now().isoformat(timespec="seconds"),
                 __import__("json").dumps(values), prediction, positive_probability)
            )

        return render_template(
            "result.html",
            prediction=prediction,
            probability=positive_probability,
            values=values,
            fields=FIELDS
        )
    except Exception as exc:
        flash(f"Could not generate prediction: {exc}", "danger")
        return redirect(url_for("dashboard"))


@app.route("/history")
@login_required
def history():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM predictions WHERE user_id=? ORDER BY id DESC",
            (session["user_id"],)
        ).fetchall()
    return render_template("history.html", rows=rows)


@app.route("/about")
@login_required
def about():
    return render_template("about.html")


@app.route("/chatbot")
@login_required
def chatbot():
    return render_template("chatbot.html")


@app.route("/chat", methods=["POST"])
@login_required
def chat():
    payload = request.get_json(silent=True) or {}

    message = payload.get("message", "")
    history = payload.get("history", [])

    if not isinstance(message, str) or not message.strip():
        return jsonify({"reply": "Please enter a question."}), 400

    message = message.strip()[:2000]

    # Read Gemini API key securely from .env
    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        return jsonify({
            "reply": "Gemini API key is missing. Please configure GEMINI_API_KEY in your .env file."
        }), 503

    instructions = """
    You are HeartWise, an educational heart-health assistant
    in an academic research prototype.

    Give clear, compassionate and concise general educational
    information about heart anatomy, cardiovascular health,
    common risk factors and healthy lifestyle topics.

    Explain medical terms simply.

    Do not diagnose patients, estimate individual clinical risk,
    prescribe medicines or interpret machine-learning predictions
    as clinical diagnoses.

    Do not claim that this application's model is clinically validated.

    Do not request identifying or highly sensitive personal information.

    For personal medical decisions, recommend consulting a qualified
    healthcare professional.

    If someone reports chest pain, severe shortness of breath,
    fainting, sudden weakness or possible heart attack or stroke
    symptoms, advise contacting local emergency services immediately.

    This is educational information, not medical advice.
    """

    try:
        # Initialize Gemini client
        client = genai.Client(api_key=api_key)

        # Convert browser conversation history into Gemini format
        contents = []

        if isinstance(history, list):
            for item in history[-10:]:
                if not isinstance(item, dict):
                    continue

                role = item.get("role")
                content = item.get("content")

                if (
                    role in ("user", "assistant")
                    and isinstance(content, str)
                    and content.strip()
                ):
                    gemini_role = "user" if role == "user" else "model"

                    contents.append(
                        types.Content(
                            role=gemini_role,
                            parts=[
                                types.Part.from_text(
                                    text=content.strip()[:2000]
                                )
                            ]
                        )
                    )

        # Add current user message
        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=message)
                ]
            )
        )

        # Generate Gemini response
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=instructions,
                max_output_tokens=500
            )
        )

        reply = (
            response.text or
            "I couldn't prepare a response just now. Please try again."
        ).strip()

        return jsonify({"reply": reply})

    except genai_errors.ClientError as e:
        app.logger.exception("Gemini chatbot request failed")

        status_code = getattr(e, "code", None)

        if status_code == 403:
            msg = (
                "The Gemini API is not enabled for this project. "
                "Please set up billing at https://aistudio.google.com/billing "
                "or generate a new API key from a different project at "
                "https://aistudio.google.com/apikey and update GEMINI_API_KEY in your .env file."
            )
        elif status_code == 404:
            msg = (
                "The configured Gemini model was not found. "
                f"Check that GEMINI_MODEL in your .env file is a valid model name. "
                f"Currently set to: '{GEMINI_MODEL}'."
            )
        elif status_code == 429:
            msg = (
                "The Gemini API rate limit or quota has been reached. "
                "Please wait a moment and try again."
            )
        elif status_code == 401:
            msg = (
                "The Gemini API key is invalid or expired. "
                "Please check GEMINI_API_KEY in your .env file."
            )
        else:
            msg = (
                f"The Gemini API returned an error (code {status_code}). "
                "Please check your API key, model name and billing status."
            )

        return jsonify({"reply": msg}), 502

    except Exception:
        app.logger.exception("Gemini chatbot request failed")

        return jsonify({
            "reply": (
                "Sorry, the AI assistant is temporarily unavailable. "
                "Please check your Flask server, Gemini API key and internet connection."
            )
        }), 502


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)