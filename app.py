"""Gradio user interface. All processing lives in logic.py."""
import gradio as gr

from logic import FeedbackAnalyzer, InputError, ModelError

analyzer = FeedbackAnalyzer()


def analyze(text):
    try:
        mood = analyzer.sentiment(text)
        summary = analyzer.summarize(text)
    except (InputError, ModelError) as exc:
        raise gr.Error(str(exc)) from exc
    return f"{mood.label} (model confidence {mood.score:.0%})", summary


demo = gr.Interface(
    fn=analyze,
    inputs=gr.Textbox(lines=8, label="Student feedback (English)"),
    outputs=[gr.Textbox(label="Sentiment"), gr.Textbox(label="Summary")],
    title="Student Feedback Analyzer",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
