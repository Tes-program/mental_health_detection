"""
Pidgin / Nigerian Slang Normalization Dictionary
==================================================
Maps Nigerian Pidgin, slang, abbreviations, and code-switched expressions
to their Standard English equivalents so downstream models can better
understand the semantic content.

This module is imported by the preprocessing pipeline.

Categories of mappings:
    1. Common Pidgin words & phrases
    2. Nigerian slang & internet shorthand
    3. Mental-health-relevant Pidgin expressions
    4. Common abbreviations found in Nigerian tweets

Usage:
    from data.scripts.pidgin_normalizer import normalize_pidgin
    clean = normalize_pidgin("I don tire for this life abeg")
"""

import re
import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pidgin → English Dictionary
# ---------------------------------------------------------------------------
# Keys are LOWERCASE. Matching is done case-insensitively.
# Multi-word phrases are listed first (longest-match-first strategy).

PIDGIN_PHRASES = {
    # ---- Multi-word phrases (must be matched BEFORE single words) ----
    "i don tire for this life": "i am tired of this life",
    "i don tire": "i am very tired",
    "i wan kpai": "i want to die",
    "make i just die": "let me just die",
    "wahala too much": "there are too many problems",
    "my head dey pain me": "i have a headache and i am stressed",
    "body no be firewood": "the body is not made of wood and needs rest",
    "i no fit do again": "i cannot do this anymore",
    "i no fit carry this load again": "i cannot bear this burden anymore",
    "life no get meaning": "life has no meaning",
    "i no wan wake up again": "i do not want to wake up again",
    "everything don spoil": "everything has gone wrong",
    "i just dey exist": "i am just existing",
    "wetin be the point": "what is the point",
    "i don give up": "i have given up",
    "i no see reason to live": "i do not see a reason to live",
    "my heart dey pain me": "my heart is hurting",
    "i dey feel empty": "i am feeling empty",
    "nothing dey make me happy": "nothing makes me happy",
    "my heart dey race": "my heart is racing",
    "i no fit sleep": "i cannot sleep",
    "fear dey catch me": "fear is catching me",
    "i dey fear tomorrow": "i am afraid of tomorrow",
    "my mind no dey rest": "my mind cannot rest",
    "i dey think too much": "i am thinking too much",
    "anxiety dey worry me": "anxiety is worrying me",
    "i no fit breathe well": "i cannot breathe well",
    "e be like say i go craze": "it seems like i will go crazy",
    "stress dey kill me": "stress is killing me",
    "pressure too much": "there is too much pressure",
    "this country don finish me": "this country has finished me",
    "wahala no dey end": "problems never end",
    "this life no balance": "this life is not balanced",
    "hustle don tear me": "hustling has torn me apart",
    "naija stress go kill person": "nigerian stress will kill someone",
    "e don do me": "i have had enough",
    "i dey battle am alone": "i am battling it alone",
    "god abeg help me": "god please help me",
    "i no fit pretend again": "i cannot pretend anymore",
    "smile dey outside pain dey inside": "smiling outside but hurting inside",
    "i dey carry am alone": "i am carrying it alone",
    "i no dey alright": "i am not alright",
    "i get problem for my mind": "i have a problem in my mind",
    "thinking don kill me": "overthinking has killed me",
    "something don do me": "something has happened to me",
    "omo i don tire": "oh i am so tired",
    "omo this life no balance": "oh this life is not balanced",
    "this wahala go finish me": "this problem will finish me",
    "no be so": "it is not like that",
    "no be small thing": "it is not a small matter",
    "na so so": "it is just",
    "how far": "how are you",
    "wetin dey happen": "what is happening",
    "wetin dey sup": "what is happening",
    "i no know": "i do not know",
    "i no sabi": "i do not know",
    "make we go": "let us go",
    "i dey come": "i am coming",
    "no wahala": "no problem",
    "e go better": "it will get better",
    "na God dey": "God is in control",
    "i dey okay": "i am okay",
    "i no dey happy": "i am not happy",
    "my belle dey pain me": "my stomach is hurting me",
    "i dey vex": "i am angry",
    "i dey mad": "i am angry",
    "i dey craze": "i am going crazy",
    "person no fit rest": "a person cannot rest",
    "dis life no easy": "this life is not easy",
    "i dey try": "i am trying",
    "nothing dey work": "nothing is working",
    "i dey feel am": "i am feeling it",
}

# ---- Single-word mappings ----
PIDGIN_WORDS = {
    # Pronouns / Subjects
    "dey": "is",
    "dem": "them",
    "una": "you all",
    "sef": "self",
    "abi": "right",
    "shey": "right",
    "sha": "though",
    "jare": "please",
    "abeg": "please",
    "biko": "please",

    # Verbs / Actions
    "sabi": "know",
    "chop": "eat",
    "gist": "gossip",
    "waka": "walk",
    "comot": "come out",
    "enter": "go into",
    "siddon": "sit down",
    "yarn": "talk",
    "kpai": "die",
    "craze": "go crazy",
    "vex": "angry",
    "baff": "dress up",
    "japa": "run away",
    "ginger": "motivate",

    # Nouns / Things
    "wahala": "problem",
    "palava": "trouble",
    "maga": "victim",
    "oga": "boss",
    "madam": "madam",
    "bros": "brother",
    "pikin": "child",
    "mama": "mother",
    "papa": "father",
    "naija": "nigeria",
    "oyibo": "foreigner",
    "kolo": "crazy",
    "gbege": "trouble",
    "kasala": "trouble",
    "yawa": "trouble",
    "shakara": "showing off",
    "owo": "money",
    "kudi": "money",
    "ego": "money",
    "begi": "begging",

    # Modifiers / Adverbs
    "well well": "very much",
    "plenty": "a lot",
    "small": "little",
    "sharp": "quickly",
    "quick": "quickly",
    "kpatakpata": "completely",
    "die": "extremely",
    "anyhow": "carelessly",

    # Common abbreviations in Nigerian tweets
    "nw": "now",
    "hw": "how",
    "dn": "done",
    "abt": "about",
    "bcos": "because",
    "cos": "because",
    "coz": "because",
    "dat": "that",
    "dis": "this",
    "dem": "them",
    "wld": "would",
    "shld": "should",
    "evry": "every",
    "tho": "though",
    "thru": "through",
    "ppl": "people",
    "govt": "government",
    "msg": "message",
    "yr": "your",
    "ur": "your",
    "urs": "yours",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "tnx": "thanks",
    "gd": "good",
    "nd": "and",
    "hv": "have",
    "wch": "which",
    "d": "the",
    "n": "and",
    "b4": "before",
    "2dy": "today",
    "2moro": "tomorrow",
    "2nyt": "tonight",
    "4rm": "from",
    "omo": "oh",
    "chai": "oh",
    "ehn": "yes",
    "ehh": "yes",
    "na": "is",
    "deh": "is",
    "bin": "been",
    "wan": "want",
    "don": "have",
    "fit": "can",
    "go": "will",
    "com": "come",
    "wey": "that",
    "wia": "where",
    "wetin": "what",
    "wen": "when",
    "wit": "with",
    "nah": "is",
    "nor": "not",
    "no": "not",
}

# Words that should NOT be replaced when they appear in certain contexts
# (to avoid over-normalization)
SKIP_IN_CONTEXT = {"go", "no", "don", "fit", "come", "small", "die", "d", "n"}


# ---------------------------------------------------------------------------
# Normalization Functions
# ---------------------------------------------------------------------------

def normalize_pidgin(text: str, use_phrases: bool = True, use_words: bool = True) -> str:
    """
    Normalize Nigerian Pidgin / slang text to Standard English equivalents.

    Processing order:
        1. Multi-word phrases (longest match first)
        2. Single-word replacements (word-boundary aware)

    Args:
        text: Input text string.
        use_phrases: Whether to apply multi-word phrase replacements.
        use_words: Whether to apply single-word replacements.

    Returns:
        Normalized text string.
    """
    if not isinstance(text, str) or not text.strip():
        return text

    result = text.lower()

    # Step 1: Multi-word phrase replacement (longest first)
    if use_phrases:
        # Sort by length descending so longer phrases match first
        sorted_phrases = sorted(PIDGIN_PHRASES.items(), key=lambda x: len(x[0]), reverse=True)
        for pidgin, english in sorted_phrases:
            # Use word-boundary-ish matching (space or start/end of string)
            pattern = re.compile(re.escape(pidgin), re.IGNORECASE)
            result = pattern.sub(english, result)

    # Step 2: Single-word replacement
    if use_words:
        tokens = result.split()
        normalized_tokens = []
        for token in tokens:
            # Strip punctuation for matching but preserve it in output
            stripped = token.strip(".,!?;:'\"()[]{}…–—")
            prefix = token[:len(token) - len(token.lstrip(".,!?;:'\"()[]{}…–—"))]
            suffix = token[len(stripped) + len(prefix):]

            # Skip context-sensitive words when they're common English too
            if stripped in SKIP_IN_CONTEXT:
                normalized_tokens.append(token)
                continue

            if stripped in PIDGIN_WORDS:
                normalized_tokens.append(prefix + PIDGIN_WORDS[stripped] + suffix)
            else:
                normalized_tokens.append(token)

        result = " ".join(normalized_tokens)

    return result


def get_pidgin_mental_health_signals(text: str) -> dict:
    """
    Check text for known Pidgin mental health expressions and return
    which categories they signal.

    Returns:
        dict with keys 'depression', 'anxiety', 'stress' — each a list
        of matched phrases.
    """
    if not isinstance(text, str):
        return {"depression": [], "anxiety": [], "stress": []}

    text_lower = text.lower()

    DEPRESSION_PHRASES = [
        "i don tire", "i wan kpai", "life no get meaning",
        "i no wan wake up", "everything don spoil", "i just dey exist",
        "i no fit do again", "wetin be the point", "i don give up",
        "make i just die", "i no see reason to live", "my heart dey pain",
        "i dey feel empty", "nothing dey make me happy", "i no dey alright",
        "i no dey happy", "thinking don kill me", "something don do me",
    ]

    ANXIETY_PHRASES = [
        "my heart dey race", "i no fit sleep", "wahala too much",
        "fear dey catch me", "i dey shake", "i dey fear tomorrow",
        "my mind no dey rest", "i dey think too much", "anxiety dey worry",
        "i no fit breathe", "e be like say i go craze",
    ]

    STRESS_PHRASES = [
        "stress dey kill", "my head dey pain", "i don tire",
        "pressure too much", "this country don finish",
        "wahala no dey end", "body no be firewood",
        "i no fit carry this load", "this life no balance",
        "hustle don tear", "naija stress", "e don do me",
        "this wahala go finish me",
    ]

    matches = {"depression": [], "anxiety": [], "stress": []}

    for phrase in DEPRESSION_PHRASES:
        if phrase in text_lower:
            matches["depression"].append(phrase)

    for phrase in ANXIETY_PHRASES:
        if phrase in text_lower:
            matches["anxiety"].append(phrase)

    for phrase in STRESS_PHRASES:
        if phrase in text_lower:
            matches["stress"].append(phrase)

    return matches


if __name__ == "__main__":
    # Quick demo
    test_texts = [
        "I don tire for this life, wahala too much abeg",
        "My head dey pain me, stress dey kill me",
        "I wan kpai, nothing dey make me happy",
        "dis is unfair of ur company going to wks nw",
        "Omo I no fit sleep, my mind no dey rest",
        "e go better, no wahala",
    ]

    print("=== Pidgin Normalization Demo ===\n")
    for text in test_texts:
        normalized = normalize_pidgin(text)
        signals = get_pidgin_mental_health_signals(text)
        active = {k: v for k, v in signals.items() if v}
        print(f"ORIGINAL:    {text}")
        print(f"NORMALIZED:  {normalized}")
        print(f"MH SIGNALS:  {active if active else 'none'}")
        print()
