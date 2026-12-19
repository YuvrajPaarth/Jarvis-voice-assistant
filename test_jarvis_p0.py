import json
import os
import time

import Jarvis


def quiet_pin_ui(monkeypatch):
    monkeypatch.setattr(Jarvis, "set_state", lambda *args, **kwargs: None)
    monkeypatch.setattr(Jarvis, "set_subtitle", lambda *args, **kwargs: None)
    monkeypatch.setattr(Jarvis, "speak", lambda *args, **kwargs: None)


def test_pin_hash_is_scrypt_salted_and_verifiable():
    first = Jarvis.hash_pin("1 2 3 4")
    second = Jarvis.hash_pin("1 2 3 4")
    assert first.startswith("scrypt$")
    assert first != second
    assert Jarvis.check_pin("1 2 3 4", first)
    assert not Jarvis.check_pin("0 0 0 0", first)


def test_missing_pin_blocks_access(monkeypatch):
    quiet_pin_ui(monkeypatch)
    monkeypatch.setattr(Jarvis, "get_pin_hash", lambda: "")
    monkeypatch.setattr(
        Jarvis, "record_audio", lambda **kwargs: (_ for _ in ()).throw(AssertionError("must not record"))
    )
    assert Jarvis.verify_pin() is False


def test_pin_lockout_persists_and_does_not_log_digits(tmp_path, monkeypatch, capsys):
    quiet_pin_ui(monkeypatch)
    state_path = str(tmp_path / "pin_state.json")
    stored = Jarvis.hash_pin("1 2 3 4")
    monkeypatch.setattr(Jarvis, "PIN_STATE_PATH", state_path)
    monkeypatch.setattr(Jarvis, "PIN_MAX_FAILED_ATTEMPTS", 1)
    monkeypatch.setattr(Jarvis, "PIN_ATTEMPTS_PER_WAKE", 1)
    monkeypatch.setattr(Jarvis, "PIN_LOCKOUT_SECS", 600)
    monkeypatch.setattr(Jarvis, "get_pin_hash", lambda: stored)
    monkeypatch.setattr(Jarvis, "record_audio", lambda **kwargs: "audio")
    monkeypatch.setattr(Jarvis, "transcribe", lambda path: "one two three four")

    assert Jarvis.verify_pin() is False
    output = capsys.readouterr().out
    assert "1234" not in output
    assert "one two three four" not in output

    state = json.loads(open(state_path).read())
    assert state["failed_attempts"] == 1
    assert state["locked_until"] > time.time()

    calls = {"n": 0}
    monkeypatch.setattr(Jarvis, "record_audio", lambda **kwargs: calls.__setitem__("n", calls["n"] + 1))
    assert Jarvis.verify_pin() is False
    assert calls["n"] == 0


def test_grounded_answer_appends_source(monkeypatch):
    evidence = [{"filename": "Earth.pdf", "document": "The Big Bang expanded.", "source": "Earth.pdf"}]
    monkeypatch.setattr(Jarvis, "verify_answer_grounding", lambda *args: {
        "supported": True, "conflict": False, "source_ids": ["S1"]
    })
    out = Jarvis.validate_grounded_answer("What is the Big Bang?", "It describes expansion.", evidence)
    assert out.endswith("Sources: Earth.pdf.")


def test_unsupported_or_conflicting_answer_abstains(monkeypatch):
    evidence = [{"filename": "Earth.pdf", "document": "Evidence", "source": "Earth.pdf"}]
    monkeypatch.setattr(Jarvis, "verify_answer_grounding", lambda *args: {
        "supported": False, "conflict": False, "source_ids": []
    })
    assert Jarvis.validate_grounded_answer("What is in my files?", "Made-up answer", evidence).startswith(
        Jarvis.ABSTAIN_ANSWER
    )

    monkeypatch.setattr(Jarvis, "verify_answer_grounding", lambda *args: {
        "supported": False, "conflict": True, "source_ids": []
    })
    out = Jarvis.validate_grounded_answer("What is in my files?", "Conflicting answer", evidence)
    assert "conflicting" in out.lower()


def test_strict_verifier_false_is_overridden_only_by_strong_fallback(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": '{"supported": false, "conflict": false, "source_ids": ["S1"]}'}

    evidence = [{
        "filename": "Earth.pdf",
        "source": "Earth.pdf",
        "document": "Hubble observed that galaxies move further apart, showing an expanding universe.",
    }]
    monkeypatch.setattr(Jarvis.requests, "post", lambda *args, **kwargs: Response())
    verdict = Jarvis.verify_answer_grounding(
        "What evidence did Hubble provide?",
        "Hubble showed that galaxies move further apart, supporting an expanding universe.",
        evidence,
    )
    assert verdict["supported"] is True


def test_no_evidence_file_question_abstains():
    assert Jarvis.validate_grounded_answer("What is in my files?", "", []) == Jarvis.ABSTAIN_ANSWER
    assert Jarvis.validate_grounded_answer("What is the capital of France?", "", []) == Jarvis.ABSTAIN_ANSWER
    assert Jarvis.validate_grounded_answer("Tell me a joke", "", []) == ""


def test_general_conversation_is_not_forced_to_cite_file_evidence(monkeypatch):
    evidence = [{"filename": "Earth.pdf", "document": "Evidence", "source": "Earth.pdf"}]
    monkeypatch.setattr(Jarvis, "verify_answer_grounding", lambda *args: (_ for _ in ()).throw(
        AssertionError("general conversation should skip grounding verifier")
    ))
    assert Jarvis.validate_grounded_answer("Tell me a joke", "A funny answer", evidence) == "A funny answer"
