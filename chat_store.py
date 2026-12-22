"""AI 질의응답 대화를 SQLite에 저장하고 불러온다."""
import sqlite3
from contextlib import closing
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "predictive_maintenance.db"
_OLD_AGENTS = {"failure", "procurement", "unknown"}  # AI를 둘로 나누던 때 저장한 값


def prepare(db_path: Path = DB_PATH) -> None:
    """표가 없으면 만들고, 대화 번호가 없던 때의 기록은 날짜별로 한 대화로 묶는다."""
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id    INTEGER,
                role       TEXT NOT NULL,
                content    TEXT NOT NULL,
                agent      TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            )
        """)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(chat_history)")}
        if "chat_id" not in columns:
            conn.execute("ALTER TABLE chat_history ADD COLUMN chat_id INTEGER")
            conn.execute("""
                UPDATE chat_history SET chat_id = (
                    SELECT MIN(id) FROM chat_history AS first
                    WHERE date(first.created_at) = date(chat_history.created_at)
                )
            """)


def load_chats(db_path: Path = DB_PATH) -> list[dict]:
    """최근에 쓴 대화부터. 제목은 첫 질문이다."""
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT chat_id, role, content, agent, created_at FROM chat_history ORDER BY id"
        ).fetchall()
    chats = {}
    for chat_id, role, content, agent, created_at in rows:
        chat = chats.pop(chat_id, None) or {"id": chat_id, "title": content, "messages": []}
        chat["day"] = created_at[:10]
        chat["messages"].append(
            {"role": role, "content": content, "sources": "" if agent in _OLD_AGENTS else agent})
        chats[chat_id] = chat  # 다시 넣어서 최근에 쓴 순서를 지킨다
    return list(reversed(chats.values()))


def save_turn(chat_id: int | None, question: str, answer: str, sources: str, db_path: Path = DB_PATH) -> int:
    """질문과 답을 저장하고 대화 번호를 돌려준다. 새 대화의 번호는 첫 질문의 id다."""
    insert = "INSERT INTO chat_history (chat_id, role, content, agent) VALUES (?, ?, ?, ?)"
    with closing(sqlite3.connect(db_path)) as conn, conn:
        first_id = conn.execute(insert, (chat_id, "user", question, "")).lastrowid
        if chat_id is None:
            chat_id = first_id
            conn.execute("UPDATE chat_history SET chat_id = ? WHERE id = ?", (chat_id, chat_id))
        conn.execute(insert, (chat_id, "assistant", answer, sources))
    return chat_id


def delete_chat(chat_id: int, db_path: Path = DB_PATH) -> None:
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("DELETE FROM chat_history WHERE chat_id = ?", (chat_id,))
