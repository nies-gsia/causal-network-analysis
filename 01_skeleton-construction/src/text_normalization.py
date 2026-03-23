# Utility functions for normalizing text.

import re

def normalize_phrase(text):
    """
    Normalize phrase for node clustering.
    - lowercase
    - remove newlines and collapse whitespace
    - remove trivial punctuation
    - simple plural-to-singular heuristics
    """
    if not isinstance(text, str):
        return ""

    t = text.lower().strip()
    t = re.sub(r"\s+", " ", t) # includes \n,\t
    t = re.sub(r"[^\w\s\-]", "", t) # keep letters, digits, underscore, hyphen

    tokens = t.split()
    norm_tokens = []

    for tok in tokens:
        # plural handling
        if re.match(r".+ies$", tok) and len(tok) > 4:
            tok = tok[:-3] + "y"
        elif re.match(r".+ses$", tok) and len(tok) > 4:
            tok = tok[:-2]
        # The following erasing "s" manipulation converts actions into action (this is okay), but also converts Paris into Pari (we do not want this). 
        # When we draw network, we must manually find such exception and revise Pari to Paris. 
        elif tok.endswith("s") and len(tok) > 3 and not tok.endswith("ss"): 
            tok = tok[:-1]
        norm_tokens.append(tok)

    return " ".join(norm_tokens)
