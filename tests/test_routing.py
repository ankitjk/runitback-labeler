from labeler.routing import after_predict

NEVER = frozenset({"respawning", "one_on_ledge"})


def seg(label, confidence):
    return {"model_label": label, "min_confidence": confidence}


def test_confident_segment_is_accepted():
    assert after_predict(seg("both_grounded", 0.9), 0.6, NEVER) == "accept"


def test_confidence_equal_to_threshold_is_accepted():
    assert after_predict(seg("both_grounded", 0.6), 0.6, NEVER) == "accept"


def test_unsure_segment_goes_to_the_llm():
    assert after_predict(seg("both_grounded", 0.59), 0.6, NEVER) == "llm"


def test_over_predicted_classes_always_go_to_the_llm():
    assert after_predict(seg("respawning", 0.99), 0.6, NEVER) == "llm"
    assert after_predict(seg("one_on_ledge", 0.99), 0.6, NEVER) == "llm"


from labeler.routing import after_llm, llm_verdict


ALL = frozenset({"respawning", "finishing_blow", "one_airborne"})  # agreement accepted on these


def opinion(model_label, llm_label):
    return {"model_label": model_label, "llm_label": llm_label}


def test_agreement_is_accepted():
    assert after_llm(opinion("respawning", "respawning"), 0, 10, False, ALL) == "accept"


def test_disagreement_goes_to_the_human_when_the_context_agent_is_off():
    assert after_llm(opinion("respawning", "one_airborne"), 0, 10, False, ALL) == "human"


def test_disagreement_goes_to_the_context_agent_when_it_is_on():
    assert after_llm(opinion("respawning", "one_airborne"), 0, 10, True, ALL) == "context"


def test_an_answer_that_failed_the_checks_goes_to_the_human_not_the_context_agent():
    assert after_llm(opinion("respawning", None), 0, 10, True, ALL) == "human"


def test_a_finishing_blow_the_model_did_not_see_is_a_disagreement_like_any_other():
    assert after_llm(opinion("one_airborne", "finishing_blow"), 0, 10, False, ALL) == "human"
    assert after_llm(opinion("finishing_blow", "finishing_blow"), 0, 10, False, ALL) == "accept"


def test_past_the_question_cap_the_human_route_becomes_defer():
    assert after_llm(opinion("respawning", "one_airborne"), 10, 10, False, ALL) == "defer"
    assert after_llm(opinion("respawning", None), 10, 10, False, ALL) == "defer"


def test_the_question_cap_does_not_stop_an_agreement():
    assert after_llm(opinion("respawning", "respawning"), 10, 10, False, ALL) == "accept"


def test_agreement_on_a_class_not_recorded_as_safe_goes_to_the_human():
    safe = frozenset({"non_gameplay"})
    assert after_llm(opinion("non_gameplay", "non_gameplay"), 0, 10, False, safe) == "accept"
    assert after_llm(opinion("one_airborne", "one_airborne"), 0, 10, False, safe) == "human"
    assert after_llm(opinion("one_airborne", "one_airborne"), 10, 10, False, safe) == "defer"
    # It is not a disagreement, so the context agent has nothing to settle.
    assert after_llm(opinion("one_airborne", "one_airborne"), 0, 10, True, safe) == "human"
    assert after_llm(opinion("non_gameplay", "non_gameplay"), 0, 10, False, frozenset()) == "human"


def test_the_verdict_does_not_depend_on_what_is_accepted():
    assert llm_verdict(opinion("one_airborne", "one_airborne")) == "agree"
    assert llm_verdict(opinion("one_airborne", "respawning")) == "disagree"
    assert llm_verdict(opinion("one_airborne", None)) == "unusable"


def test_no_threshold_means_nothing_stands_on_the_models_word():
    assert after_predict(seg("both_grounded", 0.99), None, frozenset()) == "llm"
    assert after_predict(seg("respawning", 0.99), 0.0, frozenset()) == "accept"  # an empty never-list bars no class
