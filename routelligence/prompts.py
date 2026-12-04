"""Prompt templates used in evaluation and by the optional verifier."""

MC_TEMPLATE = "Question: {question}\n{options}\nAnswer with the letter of the correct option only."

VERIFIER_TEMPLATE = (
    "{prompt}\n\nProposed answer: {answer}\n\nIs the proposed answer correct? Reply with only Yes or No."
)


def mc_prompt(question: str, labels: list[str], texts: list[str]) -> str:
    opts = "\n".join(f"{lab}) {txt}" for lab, txt in zip(labels, texts))
    return MC_TEMPLATE.format(question=question, options=opts)
