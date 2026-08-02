-- Minimal SQLite schema required by the SUCEP pipeline.
-- The real production database is confidential; this schema documents the
-- required fields and joins so that an anonymized or toy database can run the
-- complete pipeline.

CREATE TABLE IF NOT EXISTS aoi_all (
    no_id INTEGER NOT NULL,
    JobName TEXT NOT NULL,
    partNumber TEXT,
    padID TEXT,
    pos_x REAL,
    pos_y REAL,
    JudgeRes TEXT
);

CREATE TABLE IF NOT EXISTS HLH_NEW (
    ID INTEGER PRIMARY KEY,
    temperature_0 REAL,
    temperature_1 REAL,
    temperature_2 REAL,
    temperature_3 REAL,
    temperature_4 REAL,
    temperature_5 REAL,
    temperature_6 REAL,
    temperature_7 REAL,
    temperature_8 REAL,
    temperature_9 REAL,
    speed REAL
);

CREATE TABLE IF NOT EXISTS drawing (
    JobName TEXT PRIMARY KEY,
    length REAL,
    width REAL,
    height REAL
);
