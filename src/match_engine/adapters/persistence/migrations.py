"""SQL migrations, applied in ascending version order.

Each migration is a tuple of individual SQL statements so it can run inside an
explicit transaction together with its ``schema_migrations`` row. Never edit an
applied migration; add a new version instead.
"""

MIGRATIONS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (
        1,
        (
            """
            CREATE TABLE leagues (
                code TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                country TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE seasons (
                league_code TEXT NOT NULL REFERENCES leagues(code),
                season TEXT NOT NULL,
                PRIMARY KEY (league_code, season)
            )
            """,
            """
            CREATE TABLE matches (
                match_id TEXT PRIMARY KEY,
                league_code TEXT NOT NULL,
                season TEXT NOT NULL,
                match_date TEXT NOT NULL,
                home_team TEXT NOT NULL,
                away_team TEXT NOT NULL,
                home_goals INTEGER NOT NULL CHECK (home_goals >= 0),
                away_goals INTEGER NOT NULL CHECK (away_goals >= 0),
                odds_home REAL,
                odds_draw REAL,
                odds_away REAL,
                odds_source TEXT NOT NULL,
                avg_odds_home REAL,
                avg_odds_draw REAL,
                avg_odds_away REAL,
                shots_home INTEGER,
                shots_away INTEGER,
                shots_on_target_home INTEGER,
                shots_on_target_away INTEGER,
                ingested_at TEXT NOT NULL,
                FOREIGN KEY (league_code, season)
                    REFERENCES seasons(league_code, season)
            )
            """,
            "CREATE INDEX idx_matches_league_date ON matches(league_code, match_date)",
            "CREATE INDEX idx_matches_season ON matches(league_code, season)",
            """
            CREATE TABLE ingest_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                league_code TEXT NOT NULL,
                season TEXT NOT NULL,
                source_url TEXT NOT NULL,
                file_sha256 TEXT,
                byte_size INTEGER NOT NULL DEFAULT 0,
                row_count INTEGER NOT NULL DEFAULT 0,
                missing_odds_rows INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL CHECK (status IN ('completed', 'failed')),
                fetched_at TEXT NOT NULL,
                error TEXT
            )
            """,
            "CREATE INDEX idx_ingest_lookup ON ingest_log(league_code, season, status)",
        ),
    ),
    (
        2,
        (
            """
            CREATE TABLE ratings (
                match_id TEXT NOT NULL REFERENCES matches(match_id) ON DELETE CASCADE,
                team TEXT NOT NULL,
                side TEXT NOT NULL CHECK (side IN ('home', 'away')),
                league_code TEXT NOT NULL,
                season TEXT NOT NULL,
                match_date TEXT NOT NULL,
                rating_before REAL NOT NULL,
                rating_after REAL NOT NULL,
                rating_change REAL NOT NULL,
                matches_played INTEGER NOT NULL,
                PRIMARY KEY (match_id, team)
            )
            """,
            "CREATE INDEX idx_ratings_team_date ON ratings(league_code, team, match_date)",
            """
            CREATE TABLE elo_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                computed_at TEXT NOT NULL,
                config_json TEXT NOT NULL,
                match_count INTEGER NOT NULL,
                snapshot_count INTEGER NOT NULL
            )
            """,
        ),
    ),
    (
        3,
        (
            """
            CREATE TABLE context_signals (
                content_hash TEXT PRIMARY KEY,
                fixture_date TEXT NOT NULL,
                league_code TEXT NOT NULL,
                home_team TEXT NOT NULL,
                away_team TEXT NOT NULL,
                home_score INTEGER NOT NULL CHECK (home_score BETWEEN -3 AND 3),
                away_score INTEGER NOT NULL CHECK (away_score BETWEEN -3 AND 3),
                reasoning TEXT NOT NULL,
                source TEXT NOT NULL,
                model TEXT NOT NULL,
                created_at TEXT NOT NULL,
                cached_at TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX idx_context_signals_fixture
            ON context_signals(fixture_date, league_code, home_team, away_team)
            """,
        ),
    ),
    (
        4,
        (
            """
            CREATE TABLE predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                predicted_at TEXT NOT NULL,
                fixture_date TEXT NOT NULL,
                league_code TEXT NOT NULL,
                home_team TEXT NOT NULL,
                away_team TEXT NOT NULL,
                model_run_id TEXT NOT NULL,
                model_git_sha TEXT NOT NULL,
                base_home REAL NOT NULL,
                base_draw REAL NOT NULL,
                base_away REAL NOT NULL,
                final_home REAL NOT NULL,
                final_draw REAL NOT NULL,
                final_away REAL NOT NULL,
                predicted_outcome TEXT NOT NULL
                    CHECK (predicted_outcome IN ('home', 'draw', 'away')),
                confidence_tier TEXT NOT NULL
                    CHECK (confidence_tier IN ('HIGH', 'MEDIUM', 'LOW')),
                context_home_score INTEGER NOT NULL
                    CHECK (context_home_score BETWEEN -3 AND 3),
                context_away_score INTEGER NOT NULL
                    CHECK (context_away_score BETWEEN -3 AND 3),
                context_reasoning TEXT NOT NULL,
                context_source TEXT NOT NULL,
                context_model TEXT NOT NULL,
                context_created_at TEXT NOT NULL,
                context_content_hash TEXT NOT NULL,
                context_cache_hit INTEGER NOT NULL CHECK (context_cache_hit IN (0, 1)),
                log_odds_shift REAL NOT NULL,
                provisional INTEGER NOT NULL CHECK (provisional IN (0, 1)),
                provisional_reasons TEXT NOT NULL,
                data_as_of TEXT,
                what_would_change_this TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX idx_predictions_fixture
            ON predictions(fixture_date, league_code, home_team, away_team)
            """,
            "CREATE INDEX idx_predictions_model_run ON predictions(model_run_id)",
        ),
    ),
)
