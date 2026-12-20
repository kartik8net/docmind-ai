import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.models  # noqa: F401  (registers the tables)
from app.db import Base
from app.repositories import ConversationRepository


@pytest.fixture
def repo():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine, expire_on_commit=False)() as session:
        yield ConversationRepository(session)


def test_history_is_oldest_first_and_limited_to_the_latest_messages(repo):
    conv = repo.create("t")
    for i in range(4):
        repo.add_message(conv.id, "user" if i % 2 == 0 else "assistant", f"m{i}")
    history = repo.get_history(conv.id, limit=3)
    assert [m["content"] for m in history] == ["m1", "m2", "m3"]
    assert history[0]["role"] == "assistant"


def test_conversations_are_isolated(repo):
    a, b = repo.create("a"), repo.create("b")
    repo.add_message(a.id, "user", "for a")
    repo.add_message(b.id, "user", "for b")
    assert [m["content"] for m in repo.get_history(a.id)] == ["for a"]
    assert [m["content"] for m in repo.get_history(b.id)] == ["for b"]


def test_empty_conversation_has_empty_history(repo):
    assert repo.get_history(repo.create("t").id) == []