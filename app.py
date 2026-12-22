"""Hugging Face Space entry point for RobotPai."""

import os

import gradio as gr
import pandas as pd
from langchain_core.messages import HumanMessage
from robotpai.agent import build_graph
from robotpai.evaluation import run_evaluation_and_submit


class BasicAgent:
    """Callable adapter that exposes the compiled graph as a question-answering agent."""

    def __init__(self):
        self.graph = build_graph()

    def __call__(self, question: str) -> str:
        result = self.graph.invoke({"messages": [HumanMessage(content=question)]})
        return str(result["messages"][-1].content).strip()


def evaluate_and_submit(
    profile: gr.OAuthProfile | None,
) -> tuple[str, pd.DataFrame | None]:
    if profile is None or not profile.username:
        return "Please log in to Hugging Face before submitting.", None
    if not os.getenv("SPACE_ID"):
        return "SPACE_ID is not set. Run this app in its Hugging Face Space to submit.", None
    try:
        agent = BasicAgent()
    except Exception as error:
        return f"Error initializing agent: {error}", None
    return run_evaluation_and_submit(profile, agent)


with gr.Blocks() as demo:
    gr.Markdown("# RobotPai Agent Evaluation")
    gr.Markdown(
        """
        **Instructions:**

        1. Log in to Hugging Face using the button below.
        2. Click **Run Evaluation & Submit All Answers** to evaluate and submit your agent.

        ---
        Evaluation may take several minutes while the agent answers each question.
        """
    )

    gr.LoginButton()
    run_button = gr.Button("Run Evaluation & Submit All Answers")
    status_output = gr.Textbox(label="Run Status / Submission Result", lines=5, interactive=False)
    results_table = gr.DataFrame(label="Questions and Agent Answers", wrap=True)

    run_button.click(
        fn=evaluate_and_submit,
        outputs=[status_output, results_table],
    )

if __name__ == "__main__":
    space_host = os.getenv("SPACE_HOST")
    if space_host:
        print(f"Running in Hugging Face Space: https://{space_host}.hf.space")
    demo.launch(debug=True, share=False)