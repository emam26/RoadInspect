"""Small SQLite persistence layer for inspections and reviewer decisions."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path


def connect(database_path: Path) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 15000")
    return connection


def initialize_database(database_path: Path) -> None:
    with closing(connect(database_path)) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                inspection_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                created_at TEXT NOT NULL,
                width INTEGER NOT NULL CHECK(width > 0),
                height INTEGER NOT NULL CHECK(height > 0),
                model_version TEXT NOT NULL,
                source TEXT NOT NULL CHECK(source IN ('model', 'demo'))
            );

            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id TEXT PRIMARY KEY,
                inspection_id TEXT NOT NULL REFERENCES inspections(inspection_id) ON DELETE CASCADE,
                ordinal INTEGER NOT NULL,
                class_id INTEGER NOT NULL CHECK(class_id BETWEEN 0 AND 3),
                class_name TEXT NOT NULL,
                confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
                x1 REAL NOT NULL CHECK(x1 >= 0),
                y1 REAL NOT NULL CHECK(y1 >= 0),
                x2 REAL NOT NULL CHECK(x2 > x1),
                y2 REAL NOT NULL CHECK(y2 > y1),
                review_status TEXT NOT NULL DEFAULT 'pending'
                    CHECK(review_status IN ('pending', 'confirmed', 'dismissed')),
                UNIQUE(inspection_id, ordinal)
            );

            CREATE INDEX IF NOT EXISTS idx_inspections_created_at
                ON inspections(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_predictions_inspection
                ON predictions(inspection_id, ordinal);
            """
        )
        connection.commit()
