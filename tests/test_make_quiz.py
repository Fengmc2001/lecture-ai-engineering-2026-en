"""Lecture 03: tests for the make_quiz tool (no API key required)."""

import json

import pytest

from app import tools
from app.agent import agent
from pydantic_ai.models.test import TestModel


@pytest.mark.parametrize("lecture", [1, 2, 3, 5])
def test_quiz_uses_a_term_from_the_requested_lecture(lecture):
    expected = {
        (f"What does {e['term']} mean?", e["definition"])
        for e in tools.load_glossary()
        if e["lecture"] == lecture
    }
    for _ in range(20):  # The term is random, so check several draws
        quiz = json.loads(tools.make_quiz(lecture))
        assert (quiz["question"], quiz["answer"]) in expected


@pytest.mark.parametrize("lecture", [0, 4, 99])
def test_quiz_explains_when_the_lecture_has_no_terms(lecture):
    message = tools.make_quiz(lecture)
    assert f"Lecture {lecture:02d}" in message
    assert "01, 02, 03, 05" in message


def test_quiz_is_registered_with_the_agent():
    model = TestModel(call_tools=["make_quiz"])
    with agent.override(model=model):
        agent.run_sync("Give me one review question from Lecture 02")
    offered = {t.name for t in model.last_model_request_parameters.function_tools}
    assert "make_quiz" in offered
