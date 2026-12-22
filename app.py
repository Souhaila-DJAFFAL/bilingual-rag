"""Web demo. Run: python app.py"""

import gradio as gr

from bilingual_rag.pipeline import RagPipeline

rag = RagPipeline.from_settings()


def respond(question: str) -> tuple[str, str]:
    if len(question.strip()) < 3:
        return "Please type a question.", ""
    result = rag.ask(question)
    sources = "\n\n".join(f"**{s.title}** ({s.lang})\n\n> {s.text}" for s in result.sources)
    return result.answer, sources or "No source: the question was refused."


demo = gr.Interface(
    respond,
    gr.Textbox(label="Question / السؤال", rtl=False),
    [gr.Textbox(label="Answer / الإجابة"), gr.Markdown(label="Sources")],
    examples=[
        ["How many times a week can I stay home to work?"],
        ["متى تمحى تسجيلات الكاميرات؟"],
        ["Who won the football match yesterday?"],
    ],
    title="Noor City policy assistant (fictional city)",
    description=f"Answer engine: {rag.generator.name}. Embeddings: {rag.retriever.embedder.name}.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")
