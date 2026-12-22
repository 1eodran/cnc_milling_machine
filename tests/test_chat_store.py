import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chat_store


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "test.db"
    chat_store.prepare(path)
    return path


def test_turns_are_grouped_by_chat(db):
    first = chat_store.save_turn(None, "재고 알려줘", "6개", "재고 현황", db)
    second = chat_store.save_turn(None, "고장 원인은?", "방열 불량", "고장 원인", db)
    assert chat_store.save_turn(first, "그건 얼마야?", "15,000원", "재고 현황", db) == first

    chats = chat_store.load_chats(db)
    assert [c["id"] for c in chats] == [first, second]  # 방금 이어서 쓴 대화가 위로
    assert chats[0]["title"] == "재고 알려줘"
    assert [m["content"] for m in chats[0]["messages"]] == ["재고 알려줘", "6개", "그건 얼마야?", "15,000원"]


def test_delete_removes_only_that_chat(db):
    first = chat_store.save_turn(None, "가", "나", "", db)
    second = chat_store.save_turn(None, "다", "라", "", db)
    chat_store.delete_chat(first, db)
    assert [c["id"] for c in chat_store.load_chats(db)] == [second]


def test_old_table_is_moved_without_losing_messages(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE chat_history (id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT NOT NULL, "
                 "content TEXT NOT NULL, agent TEXT NOT NULL DEFAULT 'unknown', created_at TEXT NOT NULL)")
    conn.executemany("INSERT INTO chat_history (role, content, agent, created_at) VALUES (?, ?, ?, ?)", [
        ("user", "질문1", "unknown", "2026-12-21 10:00:00"),
        ("assistant", "답1", "failure", "2026-12-21 10:00:00"),
        ("user", "질문2", "unknown", "2026-12-22 10:00:00"),
    ])
    conn.commit()
    conn.close()

    chat_store.prepare(path)
    chat_store.prepare(path)  # 두 번 불러도 그대로
    chats = chat_store.load_chats(path)
    assert [c["title"] for c in chats] == ["질문2", "질문1"]
    assert chats[1]["messages"][1] == {"role": "assistant", "content": "답1", "sources": ""}
