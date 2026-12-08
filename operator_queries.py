"""Translate a desk question into a visual query, and confirmed boxes into locations."""

from collections import Counter
import re

from operator_intent_model import infer_directive
from operator_vision import FIND, TRACK, parse_prompt


_POLITE = re.compile(
    r"^(?:hey[, ]+robot(?: eye)?[ ,]+|robot(?: eye)?\s*,\s*|look\s*,\s*|please\b[ ,]*|"
    r"(?:hey|okay|ok|so|now|then|um|uh)\b[ ,]+|"
    r"(?:(?:can|could|would|will) you|would you mind|go ahead and|"
    r"i (?:want|need) (?:you|it|the camera) to|i'd like (?:you|the camera) to|tell me|let me know)\s+|"
    r"go (?=(?:look for|find|follow|track)\b))",
    re.I,
)
_FIND = re.compile(r"^(?:(?:do you|can you) see|see|spot|do we have|can i see)\s+", re.I)
_RETRY = re.compile(
    r"^(?:(?:try|check|look)(?: it| that)? (?:again|one more time)|"
    r"once again|one more time|retry|again)\b[\s,;:.!?–—-]*"
)
_LOCATION = re.compile(r"^where\s+(?!is\b|are\b)(.+?)\s+(?:is|are)$", re.I)
HELD_QUERY = "held object"
# Whisper can punctuate the same pause as a comma, a full stop, or nothing.
# Split only before instructions, so an open-vocabulary label stays intact.
_ACTION = r"(?:follow|track|keep|center|centre|find|locate|look for|search for|where|stop|pause|hold still)"
_CLAUSE_BREAK = re.compile(
    rf"(?:\s*[,;.!?]+\s*|\s+(?:and(?: then)?|now|then)\s+)"
    rf"(?=(?:(?:and|now|then|please)\s+)*(?:(?:can|could|would|will) you\s+)?{_ACTION}\b)"
)
_PICKUP = re.compile(
    r"^(?:i(?: have|'ve)? (?:just |already )?(?:took|taken|picked up|grabbed|got)|"
    r"i(?: am|'m) (?:now )?holding|i have)\s+"
)
_GRIP_SUFFIX = re.compile(
    r"\s+(?:in my (?:left |right )?hands?|(?:that |which )?(?:i(?:'m| am) holding|"
    r"i (?:just )?(?:picked up|took))|(?:around )?(?:while|as|when) i move (?:it|them)(?: around)?)$"
)
_CENTER_POSITION = (
    r"(?:centered|centred|(?:in|at) (?:the )?(?:middle|cent(?:er|re)))"
    r"(?: (?:of|in) (?:(?:the |your |my )?(?:camera |video )?(?:frame|view|screen|picture)|what you see))?"
)
_CENTERED = re.compile(rf"^(?:keep|hold|put) (.+?) {_CENTER_POSITION}$")
_CENTER_GOAL = re.compile(rf"\s+so (?:that )?(?:it|my hand|the object) (?:stays|is|remains) {_CENTER_POSITION}$")
_STOP = re.compile(
    r"^(?:stop|pause)(?: it| that| (?:following|tracking|searching(?: for)?|looking for)(?: .+)?)?$|"
    r"^(?:hold still|never mind|cancel(?: that| search| tracking)?)$|"
    r"^(?:don't|do not|never) (?:follow|track|search|look|move|keep|continue|turn)\b.*$"
)
_REFERENCE = {"it", "this", "that", "them", "one", "this one", "that one", "same one", "same object"}
_UNSPECIFIED = {"something", "anything", "a", "an", "the", "my", "object", "thing", "item"}
_MY_HAND = r"my (?:left |right )?(?:hands?|palms?)"
_HELD_QUESTION = re.compile(
    r"(?:(?:see|identify|recognize|name) (?=what\b|which\b))?"
    r"(?:(?:what(?:'?s| is| are)?|which)(?: (?:this|that|the|object|item|thing)){0,3}"
    rf"(?: (?:is|do (?:you see|i have)|can you see|i (?:have|have got)|i've got|have i got))? (?:in|on|inside) {_MY_HAND}"
    r"|(?:what|which)(?: (?:object|item|thing))? (?:am i|i'?m|i am) (?:holding|carrying)"
    rf"(?: up)?(?: (?:in|with) {_MY_HAND})?"
    rf"|(?:identify|recognize|name|see) (?:the |this )?(?:object|item|thing) in {_MY_HAND})"
    r"(?:[\s,.!?;]+(?:now|right now|(?:try |check )?again|one more time))?"
)
_PLURAL = {
    "dolls": "doll",
    "pens": "pen",
    "hands": "hand",
    "pencils": "pencil",
    "cases": "case",
    "markers": "marker",
    "chargers": "charger",
    "mugs": "mug",
    "shelves": "shelf",
    "mice": "mouse",
    "screwdrivers": "screwdriver",
    "figurines": "figurine",
}


def _clause(text):
    text = text.strip(" ,;.!?")
    text = re.sub(r",?\s+(?:please|for me)$", "", text).strip()
    text = re.sub(r"^and\s+", "", text)
    while prefix := _POLITE.match(text) or _RETRY.match(text):
        text = text[prefix.end() :].lstrip(" ,;:.!?–—-")
        if prefix.re is _RETRY:
            text = text.removeprefix("and ")
            if not text:
                return "retry", ""
    if _STOP.fullmatch(text):
        return "stop", ""
    if _HELD_QUESTION.fullmatch(text.removeprefix("show me ")):
        return "identify", HELD_QUERY
    # A pickup statement supplies a referent. Only a later directive starts a task.
    pickup = _PICKUP.match(text)
    if pickup:
        text = text[pickup.end():]
    text = re.sub(r"\s+(?:and )?(?:tell me|let me know) (?:if|when|where)\b.*$", "", text)
    text = re.sub(r"^(?:keep|start|continue) (?:tracking|following)\s+", "track ", text)
    text = _CENTERED.sub(r"track \1", text)
    text = _CENTER_GOAL.sub("", text)
    text = re.sub(r"^(?:center|centre)\s+", "track ", text)
    text = re.sub(r"\s+(?:in (?:the |my |your )?(?:camera )?frame|for me)$", "", text)
    text = _GRIP_SUFFIX.sub("", text)
    text = re.sub(r"^where's\b", "where is", text)
    text = _LOCATION.sub(r"where is \1", text)
    text = re.sub(r"^(?:follow|track) the (?:movement|motion) of\s+", "track ", text)
    if re.match(r"^what (?:can|could|should) i\b", text):
        text = "find " + text
    if not pickup and not FIND.match(text) and not TRACK.match(text):
        learned = infer_directive(text)
        if learned:
            intent, target = learned
            text = f"{intent} {target}"
    text = _FIND.sub("find ", text)
    action, phrase = parse_prompt(text)
    phrase = re.sub(r"^(?:this|that) (?!(?:one)$)", "", phrase)
    # Location, hand side and the work surface aren't separate object labels.
    if phrase in {"left hand", "right hand", "hand around"}:
        phrase = "hand"
    # A desk hand-tool query is a group, while modifiers on other queries stay intact.
    if phrase in {"tool", "hand tool", "hand tools"}:
        phrase = "tools"
    words = phrase.split()
    words[-1] = _PLURAL.get(words[-1], words[-1])
    return "remember" if pickup else action, " ".join(words)


def normalize_query(command, previous_target=None):
    """Resolve instructions and nearby pronouns while preserving novel object names."""
    text = " ".join(command.casefold().replace("’", "'").split())
    previous = previous_target if previous_target != HELD_QUERY else None
    # In an unpunctuated pickup transcript, the following action also ends the noun.
    clauses = _CLAUSE_BREAK.split(text)
    if len(clauses) == 1 and _PICKUP.match(text):
        clauses = re.split(r"\s+(?=(?:follow|track|find|locate)\s+)", text, maxsplit=1)
    for clause in clauses:
        action, phrase = _clause(clause)
        if phrase in _REFERENCE:
            if previous == HELD_QUERY:
                # Recognition has to supply the new referent first. A trailing
                # "follow it" cannot refer back to the earlier desk search.
                action, phrase = "identify", HELD_QUERY
            elif not previous:
                raise ValueError("Which object do you mean? Try “follow my hand” or name the object.")
            else:
                phrase = previous
        if phrase in _UNSPECIFIED or phrase.startswith(("something ", "anything ", "what can i ")):
            raise ValueError("What should I look for? Name the object or describe what you use it for.")
        if action in {"track", "find", "remember", "identify"}:
            previous = phrase
    return action, phrase


def pickup_context(command):
    """Whether the speaker explicitly describes holding or picking up a target."""
    text = " ".join(command.casefold().replace("’", "'").split())
    return bool(re.search(r"\bin my (?:left |right )?hands?\b|\bi(?:'m| am) holding\b|"
                          r"\bi(?: have|'ve)? (?:just |already )?(?:took|taken|picked up|grabbed)\b", text))


def location(box, shape):
    """Use the same image zones for the spoken-style answer and the telemetry."""
    x1, y1, x2, y2 = box
    x = (x1 + x2) / (2 * shape[1])
    y = (y1 + y2) / (2 * shape[0])
    horiz = "LEFT" if x < 0.38 else "RIGHT" if x > 0.62 else "CENTER"
    vert = "UPPER" if y < 0.36 else "LOWER" if y > 0.64 else "MIDDLE"
    return f"{vert} {horiz}"


def location_answer(phrase, matches, shape):
    """Describe the confirmed, query-matched instances supplied for this frame."""
    if not phrase:
        return ""
    if not matches:
        return f"I haven’t located the {phrase} in this view."
    counts = Counter((v.label, location(v.box, shape).lower()) for v in matches)
    items = []
    for (label, zone), count in counts.items():
        name = f"the {label}" if count == 1 else f"{label} (×{count})"
        items.append(f"{name} in the {'center' if zone == 'middle center' else zone}")
    if len(items) == 1:
        return f"I see {items[0]}."
    return f"I see {', '.join(items[:-1])} and {items[-1]}."
