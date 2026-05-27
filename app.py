from transformers import pipeline
import gradio as gr

# Load summarization model
summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)

# Function
def summarize_text(text, max_len, min_len):

    # Validation
    if not text.strip():
        return "Please enter some text."

    if min_len > max_len:
        return "Minimum length should be smaller than maximum length."

    # Generate summary
    summary = summarizer(
        text,
        max_length=int(max_len),
        min_length=int(min_len),
        do_sample=False
    )

    return summary[0]['summary_text']


# Gradio UI
interface = gr.Interface(
    fn=summarize_text,

    inputs=[
        gr.Textbox(
            lines=15,
            placeholder="Paste your article here...",
            label="Article Input"
        ),

        gr.Slider(
            minimum=20,
            maximum=200,
            value=80,
            step=10,
            label="Max Summary Length"
        ),

        gr.Slider(
            minimum=10,
            maximum=100,
            value=20,
            step=10,
            label="Min Summary Length"
        )
    ],

    outputs=gr.Textbox(
        lines=8,
        label="Generated Summary"
    ),

    title="AI-Powered Article Summarizer",

    description="""
    Paste a long article and generate a concise AI summary using Hugging Face Transformers.
    Adjust max_length and min_length using sliders.
    """
)

# Launch app
interface.launch(share=True)