from kbd.data.schema import Example
from kbd.data.ids import hash_id


def test_example_to_dict_roundtrip():
    e = Example(
        id="abc123",
        domain="general",
        label="answerable",
        subtype="real_fact",
        question="What is the capital of France?",
        answer="Paris",
        source="trivia_qa",
    )
    d = e.to_dict()
    assert d["question"] == "What is the capital of France?"
    assert d["metadata"] == {}


def test_hash_id_stable():
    a = hash_id("a", "b", "c")
    b = hash_id("a", "b", "c")
    assert a == b
    assert len(a) == 12


def test_hash_id_distinct():
    a = hash_id("general", "answerable", "Q1")
    b = hash_id("general", "answerable", "Q2")
    assert a != b
