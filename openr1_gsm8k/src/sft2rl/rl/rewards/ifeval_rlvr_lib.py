"""Vendored Tulu-3 RLVR instruction-following validators (`allenai/RLVR-IFeval`).

Faithful port of allenai/open-instruct `open_instruct/if_functions.py` (fetched
2026-07-21). Each row of RLVR-IFeval carries a `ground_truth` JSON blob naming one
`func_name` plus its arguments; the constraint is satisfied iff that function returns
True, so the reward is BINARY per prompt (unlike the google-IFEval reward in
`ifeval_reward.py`, which averages over a prompt's several instructions).

Kept deliberately close to upstream — semantics here define the reward, so drift
would silently change what the policy is optimized for. Two documented departures:

1. `validate_response_language` is NOT ported. It needs `langdetect`, and no row of
   RLVR-IFeval uses it (the dataset exercises exactly the 24 functions below).
2. `validate_choice` accepts a string for `options` and splits it on commas. Upstream
   annotates the parameter as a list, but RLVR-IFeval stores it as a string
   (e.g. "a), b), c), d)"); upstream's `any(option in text for option in options)`
   would then iterate CHARACTERS and pass on almost any text, making the constraint a
   no-op worth free reward on ~4% of the data. We normalize instead. Set
   ``STRICT_UPSTREAM_CHOICE = True`` to reproduce upstream's behaviour exactly.
"""

from __future__ import annotations

import json
import re

# Flip to True to reproduce upstream's degenerate string-iteration for validate_choice.
STRICT_UPSTREAM_CHOICE = False


# Include keywords: Include keywords {keyword1}, {keyword2} in your response.
def verify_keywords(text, keyword_list):
    response_lower = text.lower()
    return all(keyword.lower() in response_lower for keyword in keyword_list)


# Keyword Frequency: the word {word} should appear {N} times.
def verify_keyword_frequency(text, word, N):
    text = text.lower()
    keyword = word.lower()
    words = re.findall(r"\b\w+\b", text)
    actual_count = sum(1 for w in words if w == keyword)
    return actual_count == N


# Forbidden Words: do not include keywords {forbidden_words}.
def validate_forbidden_words(text, forbidden_words):
    text_lower = text.lower()
    found = [w for w in forbidden_words if w.lower() in text_lower]
    return len(found) == 0


# Letter Frequency: the letter {letter} should appear {N} times (case-sensitive).
def verify_letter_frequency(text: str, letter: str, N: int) -> bool:
    if len(letter) != 1:
        raise ValueError("Letter parameter must be a single character")
    return text.count(letter) == N


# Number Paragraphs: {N} paragraphs separated by the markdown divider '* * *'.
def verify_paragraph_count(text: str, N: int) -> bool:
    def clean_text(t: str) -> str:
        return "\n".join(line.strip() for line in t.splitlines()).strip()

    text = clean_text(text)
    paragraphs = text.split("* * *")
    actual_count = len(paragraphs)
    valid = [p.strip() for p in paragraphs if p.strip()]
    if len(valid) != actual_count:
        return False
    return actual_count == N


# Number Words: at least / around / at most {N} words. 'around' = +-10% (min 1).
def validate_word_constraint(text: str, N: int, quantifier: str) -> bool:
    actual_count = len(text.strip().split())
    tolerance = max(round(N * 0.1), 1)
    if quantifier == "at least":
        return actual_count >= N
    if quantifier == "at most":
        return actual_count <= N
    if quantifier == "around":
        return abs(actual_count - N) <= tolerance
    return False


# Number Sentences: at least / around / at most {N} sentences. 'around' = +-1.
def verify_sentence_constraint(text: str, N: int, quantifier: str) -> bool:
    sentences = re.split(r"(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|!)\s", text)
    actual_count = len(sentences)
    if quantifier == "at least":
        return actual_count >= N
    if quantifier == "around":
        return abs(actual_count - N) <= 1
    if quantifier == "at most":
        return actual_count <= N
    return False


# {N} paragraphs (split on blank lines); the {i}-th starts with {first_word}.
def validate_paragraphs(text, N, first_word, i):
    paragraphs = text.split("\n\n")
    if len(paragraphs) != N:
        return False
    return bool(paragraphs[i - 1].strip().startswith(first_word))


# Postscript starting with {postscript_marker}.
def verify_postscript(text, postscript_marker):
    if postscript_marker in text:
        marker_index = text.find(postscript_marker)
        remaining_text = text[marker_index:].strip()
        return len(remaining_text) > len(postscript_marker)
    return False


# At least {N} [bracketed] placeholders.
def validate_placeholders(text: str, N: int) -> bool:
    return len(re.findall(r"\[(.*?)\]", text)) >= N


# Exactly {N} markdown bullet points.
def verify_bullet_points(text: str, N: int) -> bool:
    lines = text.split("\n")
    bullets = [ln.strip() for ln in lines if ln.strip().startswith(("*", "-"))]
    return len(bullets) == N


# A title wrapped in <<double angular brackets>>.
def validate_title(text: str) -> bool:
    return len(re.findall(r"<<(.*?)>>", text)) > 0


# Answer with one of the following options: {options}.  (see module docstring, note 2)
def validate_choice(text: str, options) -> bool:
    if isinstance(options, str) and not STRICT_UPSTREAM_CHOICE:
        options = [o.strip() for o in options.split(",") if o.strip()]
    return any(option in text for option in options)


# At least {N} *highlighted sections*.
def validate_highlighted_sections(text: str, N: int) -> bool:
    return len(re.findall(r"\*(.*?)\*", text)) >= N


# {N} sections, each beginning with {section_splitter}.
def validate_sections(text: str, N: int, section_splitter: str) -> bool:
    sections = text.split(section_splitter)
    if sections[0] == "":
        sections.pop(0)
    return len(sections) == N


# Entire output wrapped in JSON.
def validate_json_format(text: str) -> bool:
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


# Repeat the request verbatim before answering.
def validate_repeat_prompt(text: str, original_prompt: str) -> bool:
    return bool(text.startswith(original_prompt))


# Two different responses separated by exactly one '******'.
def validate_two_responses(text: str) -> bool:
    if text.count("******") == 1:
        first, second = text.split("******")
        if first.strip() != second.strip():
            return True
    return False


# Entire response in capital letters.
def validate_uppercase(text: str) -> bool:
    return text == text.upper()


# Entire response in lowercase.
def validate_lowercase(text: str) -> bool:
    return text == text.lower()


# ALL-CAPS words appear at least / around / at most {N} times.
def validate_frequency_capital_words(text: str, N: int, quantifier: str) -> bool:
    words = re.findall(r"\b[A-Z]+\b", text)
    if quantifier == "at least":
        return len(words) >= N
    if quantifier == "around":
        return abs(len(words) - N) <= max(round(N * 0.1), 1)
    if quantifier == "at most":
        return len(words) <= N
    return False


# Finish with this exact phrase; nothing may follow.
def validate_end(text: str, end_phrase: str) -> bool:
    return bool(text.endswith(end_phrase))


# Wrap the entire response in double quotation marks.
def validate_quotation(text: str) -> bool:
    return bool(text.startswith('"') and text.endswith('"'))


# No commas anywhere.
def validate_no_commas(text: str) -> bool:
    return "," not in text


IF_FUNCTIONS_MAP = {
    "verify_keywords": verify_keywords,
    "verify_keyword_frequency": verify_keyword_frequency,
    "validate_forbidden_words": validate_forbidden_words,
    "verify_letter_frequency": verify_letter_frequency,
    "verify_paragraph_count": verify_paragraph_count,
    "validate_word_constraint": validate_word_constraint,
    "verify_sentence_constraint": verify_sentence_constraint,
    "validate_paragraphs": validate_paragraphs,
    "verify_postscript": verify_postscript,
    "validate_placeholders": validate_placeholders,
    "verify_bullet_points": verify_bullet_points,
    "validate_title": validate_title,
    "validate_choice": validate_choice,
    "validate_highlighted_sections": validate_highlighted_sections,
    "validate_sections": validate_sections,
    "validate_json_format": validate_json_format,
    "validate_repeat_prompt": validate_repeat_prompt,
    "validate_two_responses": validate_two_responses,
    "validate_uppercase": validate_uppercase,
    "validate_lowercase": validate_lowercase,
    "validate_frequency_capital_words": validate_frequency_capital_words,
    "validate_end": validate_end,
    "validate_quotation": validate_quotation,
    "validate_no_commas": validate_no_commas,
}
