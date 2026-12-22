"""Fetch benchmark questions, run the agent, and submit its answers."""

import os
from typing import Any

import gradio as gr
import pandas as pd
import requests

DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"
REQUEST_TIMEOUT_SECONDS = 15
SUBMISSION_TIMEOUT_SECONDS = 60


def _response_detail(response: requests.Response) -> str:
    try:
        error_body = response.json()
    except requests.exceptions.JSONDecodeError:
        return response.text[:500]
    if not isinstance(error_body, dict):
        return response.text[:500]
    return str(error_body.get("detail", response.text))


def run_evaluation_and_submit(
    profile: gr.OAuthProfile | None,
    agent: Any,
) -> tuple[str, pd.DataFrame | None]:
    """Run the agent against all benchmark questions and submit the answers."""
    if profile is None or not profile.username:
        return "Please log in to Hugging Face before submitting.", None

    space_id = os.getenv("SPACE_ID")
    if not space_id:
        return "SPACE_ID is not set. Run this app in its Hugging Face Space to submit.", None

    username = profile.username.strip()
    agent_code = f"https://huggingface.co/spaces/{space_id}/tree/main"
    results_log: list[dict[str, str]] = []
    answers_payload: list[dict[str, str]] = []

    try:
        response = requests.get(
            f"{DEFAULT_API_URL}/questions",
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        questions: Any = response.json()
    except requests.exceptions.JSONDecodeError as error:
        return f"Error decoding server response for questions: {error}", None
    except requests.exceptions.RequestException as error:
        return f"Error fetching questions: {error}", None

    if not isinstance(questions, list) or not questions:
        return "The questions endpoint returned an empty or invalid response.", None

    for question_item in questions:
        if not isinstance(question_item, dict):
            continue
        task_id = question_item.get("task_id")
        question_text = question_item.get("question")
        if not task_id or not isinstance(question_text, str):
            continue

        try:
            submitted_answer = str(agent(question_text)).strip()
            answers_payload.append(
                {"task_id": str(task_id), "submitted_answer": submitted_answer}
            )
            displayed_answer = submitted_answer
        except Exception as error:
            displayed_answer = f"AGENT ERROR: {error}"

        results_log.append(
            {
                "Task ID": str(task_id),
                "Question": question_text,
                "Submitted Answer": displayed_answer,
            }
        )

    results_dataframe = pd.DataFrame(results_log)
    if not answers_payload:
        return "The agent did not produce any answers to submit.", results_dataframe

    submission_data = {
        "username": username,
        "agent_code": agent_code,
        "answers": answers_payload,
    }

    try:
        response = requests.post(
            f"{DEFAULT_API_URL}/submit",
            json=submission_data,
            timeout=SUBMISSION_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict):
            return "Submission failed: The server returned an invalid response.", results_dataframe
    except requests.exceptions.HTTPError as error:
        detail = _response_detail(error.response) if error.response is not None else str(error)
        status_code = error.response.status_code if error.response is not None else "unknown"
        return (
            f"Submission failed: Server responded with status {status_code}. {detail}",
            results_dataframe,
        )
    except requests.exceptions.Timeout:
        return "Submission failed: The request timed out.", results_dataframe
    except requests.exceptions.JSONDecodeError as error:
        return f"Submission failed: The server returned invalid JSON - {error}", results_dataframe
    except requests.exceptions.RequestException as error:
        return f"Submission failed: Network error - {error}", results_dataframe

    status = (
        "Submission successful!\n"
        f"User: {result.get('username', username)}\n"
        f"Overall Score: {result.get('score', 'N/A')}% "
        f"({result.get('correct_count', '?')}/{result.get('total_attempted', '?')} correct)\n"
        f"Message: {result.get('message', 'No message received.')}"
    )
    return status, results_dataframe
