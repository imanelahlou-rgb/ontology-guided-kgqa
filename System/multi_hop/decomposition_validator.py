from typing import Optional


def validate_decomposition(
    subquestions: list[dict],
    original_question_entities: list[str],
) -> tuple[bool, Optional[str]]:
    """
    Validate a decomposition against minimal structural rules.
    
    Args:
        subquestions: list of dicts, each with keys "text" (str) and 
            "entities" (list of str).
        original_question_entities: normalized surface forms of named 
            entities extracted from the full original question.
    
    Returns:
        (is_valid, error_message). error_message is None if valid.
    
    Rules enforced:
      1. Decomposition must be non-empty.
      2. Each sub-question must be a dict with keys "text" and "entities".
      3. sq_1 MUST have at least one entity in its entities list 
         (anchor must be explicit for the first hop).
      4. All entities declared in any sub-question MUST be present in 
         original_question_entities (no invented entities).
    
    Note: rules on number of hops per sub-question and number of entities 
    per sub-question are intentionally NOT enforced here — the retrieval 
    pipeline handles those concerns.
    """
    if not subquestions:
        return False, "Empty decomposition."
    
    original_set = {e.lower().strip() for e in original_question_entities}
    
    for i, sq in enumerate(subquestions, start=1):
        if not isinstance(sq, dict):
            return False, f"sq_{i} is not a dict: {sq!r}"
        
        if "text" not in sq or "entities" not in sq:
            return False, (
                f"sq_{i} is missing required keys 'text' or 'entities': {sq!r}"
            )
        
        if not isinstance(sq["text"], str) or not sq["text"].strip():
            return False, f"sq_{i} has invalid 'text': {sq['text']!r}"
        
        if not isinstance(sq["entities"], list):
            return False, (
                f"sq_{i} has invalid 'entities' (not a list): {sq['entities']!r}"
            )
        
        # Rule 3: sq_1 must have at least one entity
        if i == 1 and len(sq["entities"]) == 0:
            return False, (
                f"sq_1 must contain at least one named entity in its "
                f"'entities' list, got empty list. Text: {sq['text']!r}"
            )
        
        # Rule 4: declared entities must come from the original question
        for entity in sq["entities"]:
            if entity.lower().strip() not in original_set:
                return False, (
                    f"sq_{i} declares entity {entity!r} which is not present "
                    f"in the original question's named entities "
                    f"{sorted(original_set)!r}"
                )
    
    return True, None
