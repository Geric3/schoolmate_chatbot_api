from datetime import date

from routers.chat import (
    _continue_text_answer,
    _paginate_answer,
    _render_attendance_report,
    _request_missing,
    _start_student_request,
)
from services.intent_service import classify, parse_month_period
from services.language_service import detect_language


def test_language_is_detected_from_user_message():
    assert detect_language("Mon rapport de présence pour octobre") == "fr"
    assert detect_language("Please show my attendance report") == "en"
    assert detect_language("yes", "fr") == "en"
    assert detect_language("oui", "en") == "fr"


def test_attendance_intent_extracts_month_period_in_both_languages():
    french = classify("Mon rapport de présence pour octobre 2026")
    english = classify("Show my attendance for January 2027")

    assert french.name == "attendance"
    assert french.entities["period_start"] == "2026-10-01"
    assert french.entities["period_end"] == "2026-10-31"
    assert english.name == "attendance"
    assert english.entities["period_start"] == "2027-01-01"
    assert english.entities["period_end"] == "2027-01-31"


def test_month_period_accepts_numeric_and_accented_months():
    assert parse_month_period("février 2027") == (date(2027, 2, 1), date(2027, 2, 28))
    assert parse_month_period("02/2027") == (date(2027, 2, 1), date(2027, 2, 28))


def test_attendance_question_without_a_period_is_still_recognized():
    intent = classify("What is my attendance report?")
    assert intent.name == "attendance"
    assert "period_start" not in intent.entities


def test_student_request_problems_are_distinguished_from_grade_lookups():
    assert classify("I don't have my marks in Accounting").name == "request_help"
    assert classify("My exam mark is not available").name == "request_help"
    assert classify("The score is not what I earned").name == "request_help"
    assert classify("My name is written incorrectly").name == "request_help"
    assert classify("Please write a request because my name is misspelled").name == "request_help"
    assert classify("Please write a request to correct my grade").name == "request_help"
    assert classify("Aide-moi à rédiger une requête").name == "request_help"
    assert classify("Show me my grades").name == "grades"


def test_request_flow_uses_profile_and_requests_only_missing_details():
    profile = {"speciality_field": "Management", "level": "2"}
    flow = _start_student_request("I don't have my marks in Accounting")

    assert flow["kind"] == "grade"
    assert flow["subject"] == "Accounting"
    assert _request_missing(flow, profile) == []


def test_attendance_report_recap_and_continuation_prompt_are_localized():
    report = {
        "present_count": 6,
        "unconfirmed_count": 5,
        "total": 11,
        "rows": [],
        "has_more": True,
    }

    french = _render_attendance_report(report, "2026-10-01", "fr")
    english = _render_attendance_report(report, "2026-10-01", "en")

    assert "Présences confirmées : 6" in french
    assert "Absences ou présences non confirmées : 5" in french
    assert "répondez « oui » ou « non »" in french
    assert "Confirmed attendance: 6" in english
    assert "reply “yes” or “no”" in english


def test_long_responses_are_paginated_and_continue_without_losing_entries():
    state = {}
    answer = "\n".join(f"- Entry {index}: " + ("detail " * 35) for index in range(20))

    first_page = _paginate_answer(state, answer, "en", "faq")
    flow = state["flow"]
    continued = []
    while flow.get("action") == "text_more":
        continued.append(_continue_text_answer(state, "en", flow))
        flow = state.get("flow", {})

    complete = "\n".join([first_page, *continued])
    assert "Would you like me to show the rest?" in first_page
    assert all(f"Entry {index}:" in complete for index in range(20))
    assert state == {}
