"""Where a segment goes next. Plain functions, so the graph and the evaluation share them."""


def after_predict(segment: dict, threshold: float | None, never_alone: frozenset[str]) -> str:
    """Return "accept" if the model's label can stand alone, otherwise "llm".

    `threshold` None means no threshold was measured for this model: nothing stands alone.
    """
    if threshold is None or segment["model_label"] in never_alone:
        return "llm"
    if segment["min_confidence"] < threshold:
        return "llm"
    return "accept"


def llm_verdict(segment: dict) -> str:
    """How the first LLM's answer compares with the model's: "agree", "disagree" or "unusable"."""
    if segment.get("llm_label") is None:
        return "unusable"  # the answer failed the checks
    return "agree" if segment["llm_label"] == segment["model_label"] else "disagree"


def after_llm(
    segment: dict, questions_asked: int, max_questions: int, use_context_agent: bool,
    agree_classes: frozenset[str],
) -> str:
    """Where a segment goes once the first LLM has answered: "accept", "context", "human" or "defer".

    Agreement is accepted only on `agree_classes`, the classes on which it was
    measured to be safe for this model. Agreement on any other class goes to the person.
    """
    to_human = "human" if questions_asked < max_questions else "defer"
    verdict = llm_verdict(segment)
    if verdict == "agree" and segment["model_label"] in agree_classes:
        return "accept"
    if verdict == "disagree" and use_context_agent:
        return "context"
    return to_human
