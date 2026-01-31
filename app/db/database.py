import sqlite3
from pathlib import Path
import numpy as np

# Database location
DB_PATH = Path("data/db/attendance.db")

def get_connection():
    """
    Create a SQLite connection.
    Enables foreign key enforcement.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def initialize_database():
    """
    Create required tables if they do not exist.
    Safe to run multiple times.
    """
    conn = get_connection()
    cursor = conn.cursor()

    # Students table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            embedding BLOB NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    # Attendance table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            date TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(student_id, date),
            FOREIGN KEY(student_id) REFERENCES students(id)
        );
    """)

    conn.commit()
    conn.close()

def insert_student(name: str, embedding: np.ndarray):
    """
    Insert a new student with averaged embedding into the database.
    """
    conn = get_connection()
    cursor = conn.cursor()

    # Convert embedding to bytes (float32)
    embedding_blob = embedding.astype(np.float32).tobytes()

    cursor.execute(
        "INSERT INTO students (name, embedding) VALUES (?, ?)",
        (name, embedding_blob)
    )

    conn.commit()
    conn.close()

def load_students():
    """
    Load all enrolled students and their embeddings.
    Returns list of dicts: {id, name, embedding}
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT id, name, embedding FROM students")
    rows = cursor.fetchall()
    conn.close()

    students = []
    for student_id, name, blob in rows:
        embedding = np.frombuffer(blob, dtype=np.float32)
        students.append({
            "id": student_id,
            "name": name,
            "embedding": embedding
        })

    return students