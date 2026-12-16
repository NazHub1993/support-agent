import psycopg
from psycopg.types.json import Json 


from support_agent.config import get_settings
settings=get_settings()
DATABASE_URL=settings.database_url.get_secret_value()

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS tickets (
    id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    status        TEXT NOT NULL DEFAULT 'open',
    reason        TEXT NOT NULL,
    question      TEXT NOT NULL,
    chat_history  JSONB NOT NULL DEFAULT '[]',
    phone         TEXT
);

-- Tables created before the phone column existed get it added.
ALTER TABLE tickets ADD COLUMN IF NOT EXISTS phone TEXT;
"""


def create_tickets_table() -> None:
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(CREATE_TABLE_SQL)


def create_ticket(reason: str, question: str, chat_history: list[dict], phone: str = "") ->int:
    """Save a ticket and return its id."""
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "INSERT INTO tickets (reason, question, chat_history, phone) "
            "VALUES (%s, %s, %s, %s) RETURNING id",
            (reason, question, Json(chat_history), phone or None),
        ).fetchone()
    return row[0]
