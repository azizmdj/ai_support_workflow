import pytest

from triage_agent.runtime import DEFAULT_REVIEWER, RuntimeSettings, load_runtime, parse_route


def test_defaults_when_nothing_is_set():
    assert load_runtime({}) == RuntimeSettings(db_path=None, reviewer_id=DEFAULT_REVIEWER, provider_route=None)


@pytest.mark.parametrize("value", ["", ":memory:"])
def test_empty_or_memory_db_means_in_memory(value):
    assert load_runtime({"TRIAGE_DB": value}).db_path is None


def test_values_are_read():
    runtime = load_runtime({"TRIAGE_DB": "/data/triage.db", "TRIAGE_REVIEWER": "rev-9", "TRIAGE_PROVIDER": "a, b"})
    assert runtime == RuntimeSettings(db_path="/data/triage.db", reviewer_id="rev-9", provider_route=("a", "b"))


def test_empty_reviewer_and_route_fall_back_to_defaults():
    runtime = load_runtime({"TRIAGE_REVIEWER": "", "TRIAGE_PROVIDER": " , "})
    assert (runtime.reviewer_id, runtime.provider_route) == (DEFAULT_REVIEWER, None)


def test_parse_route():
    assert parse_route("fake") == ("fake",)
    assert parse_route(" openai_main , fake ,") == ("openai_main", "fake")
    assert parse_route("") is None


def test_api_keys_are_not_part_of_the_settings():
    runtime = load_runtime({"OPENAI_API_KEY": "test-key-not-real-0009"})
    assert "test-key-not-real-0009" not in repr(runtime)
