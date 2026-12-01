"""
Database Helper Module
----------------------
Manages SQLite database operations for logging facial expression detection
records, retrieving history, computing statistical summaries for Chart.js,
and clearing detection logs.
"""

import os
import sqlite3
from datetime import datetime

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(CURRENT_DIR, "database.db")

TARGET_EMOTIONS = ['Happy', 'Sad', 'Angry', 'Fear', 'Surprise', 'Neutral', 'Disgust']


def get_connection():
    """Returns a SQLite connection with row factory enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initializes the database schema if not present."""
    os.makedirs(CURRENT_DIR, exist_ok=True)
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detection_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            expression TEXT NOT NULL,
            confidence REAL NOT NULL,
            face_count INTEGER NOT NULL DEFAULT 1,
            notes TEXT DEFAULT ''
        )
    """)
    conn.commit()

    # Check if empty; if so, populate with initial educational sample records
    cursor.execute("SELECT COUNT(*) FROM detection_history")
    count = cursor.fetchone()[0]
    if count == 0:
        _seed_demo_records(cursor)
        conn.commit()

    conn.close()


def _seed_demo_records(cursor):
    """Inserts initial demonstration records for college project presentation."""
    samples = [
        ("2026-10-02", "10:15:20", "Happy", 92.4, 1, "Classroom presentation"),
        ("2026-10-02", "10:18:45", "Neutral", 84.1, 1, "Baseline detection"),
        ("2026-10-02", "10:22:10", "Surprise", 88.7, 2, "Reactivity test"),
        ("2026-10-02", "10:30:15", "Happy", 95.0, 1, "Smile gesture"),
        ("2026-10-02", "10:35:40", "Sad", 76.5, 1, "Frown gesture"),
        ("2026-10-02", "10:41:05", "Neutral", 81.3, 3, "Multi-person group"),
        ("2026-10-02", "10:48:30", "Angry", 79.2, 1, "Tense brow feature"),
        ("2026-10-02", "10:55:12", "Fear", 71.8, 1, "Raised eyebrow test"),
        ("2026-10-02", "11:02:44", "Happy", 93.6, 2, "Pair laughter"),
        ("2026-10-02", "11:15:30", "Disgust", 74.0, 1, "Nose wrinkle test"),
        ("2026-10-02", "11:25:10", "Neutral", 85.9, 1, "Reading screen"),
        ("2026-10-02", "11:32:00", "Happy", 90.1, 1, "Demo approval")
    ]
    cursor.executemany("""
        INSERT INTO detection_history (date, time, expression, confidence, face_count, notes)
        VALUES (?, ?, ?, ?, ?, ?)
    """, samples)


def add_detection(expression, confidence, face_count=1, notes=""):
    """
    Inserts a new detection record into the database.
    
    Args:
        expression (str): Detected emotion name.
        confidence (float): Confidence score percentage (0-100).
        face_count (int): Number of faces visible in the frame.
        notes (str): Optional context notes.
    """
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO detection_history (date, time, expression, confidence, face_count, notes)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (date_str, time_str, expression, float(confidence), int(face_count), notes))
    conn.commit()
    inserted_id = cursor.lastrowid
    conn.close()
    return inserted_id


def get_history(limit=100):
    """
    Retrieves the most recent detection history rows.
    
    Args:
        limit (int): Maximum records to retrieve.
        
    Returns:
        list of dict: Historical detections.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, date, time, expression, confidence, face_count, notes
        FROM detection_history
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]


def clear_history():
    """Removes all stored records from detection history."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM detection_history")
    conn.commit()
    conn.close()
    return True


def get_statistics():
    """
    Computes summary metrics and per-expression distribution for Chart.js.
    
    Returns:
        dict: Aggregated analytics.
    """
    conn = get_connection()
    cursor = conn.cursor()

    # Total records
    cursor.execute("SELECT COUNT(*), AVG(confidence), MAX(face_count) FROM detection_history")
    row = cursor.fetchone()
    total = row[0] or 0
    avg_conf = round(float(row[1]), 1) if row[1] else 0.0
    max_faces = row[2] or 0

    # Counts per emotion
    cursor.execute("""
        SELECT expression, COUNT(*) as cnt
        FROM detection_history
        GROUP BY expression
    """)
    counts_map = {r['expression']: r['cnt'] for r in cursor.fetchall()}

    # Ensure all 7 emotions are represented
    distribution = {emo: counts_map.get(emo, 0) for emo in TARGET_EMOTIONS}

    # Find dominant expression
    dominant = max(distribution, key=distribution.get) if total > 0 else "None"

    # Recent 10 timeline points
    cursor.execute("""
        SELECT time, expression, confidence
        FROM detection_history
        ORDER BY id DESC
        LIMIT 10
    """)
    recent_timeline = [dict(r) for r in cursor.fetchall()]
    recent_timeline.reverse()  # Chronological order

    conn.close()

    return {
        'total_detections': total,
        'avg_confidence': avg_conf,
        'dominant_expression': dominant,
        'max_faces': max_faces,
        'distribution': distribution,
        'recent_timeline': recent_timeline
    }
