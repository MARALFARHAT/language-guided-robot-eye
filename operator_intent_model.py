"""Small supervised English intent model for a spoken prefix followed by an object.

Each training example is the part before the object description. Fitting IDF
on these examples lets the same model retrieve an intent for an unseen prefix
while copying the user's object words verbatim. No microphone data is used.
"""

from collections import Counter, defaultdict
from functools import lru_cache
from math import log, sqrt


TRAINING_CUES = {
    "find": (
        "help me find", "help me locate", "try to locate", "try to find",
        "see if you can spot", "check whether you can find", "see if you can find",
        "check if there is", "check if you see", "check the desk for",
        "take a look around for", "look around for", "have a look for",
        "look on the desk for", "scan the desk for", "scan for", "search the desk for",
        "can you point out", "point out", "tell me where to find",
        "tell me if you can see", "is there any sign of", "look to see if there is",
        "could you spot", "try to spot", "i am looking for", "i'm looking for",
    ),
    "track": (
        "keep an eye on", "can you keep an eye on", "keep your eye on",
        "keep track of", "keep tabs on", "keep watching", "keep following",
        "try to follow", "please continue tracking", "continue to follow",
        "stay focused on", "stay with", "focus the camera on", "focus on",
        "have the camera follow", "make the camera follow", "turn the camera to follow", "get it to follow",
        "have the camera track", "point the camera at", "aim the camera at",
        "keep the camera on", "keep the camera following", "start tracking",
        "start to follow", "watch the movement of", "follow the movement of",
    ),
    "other": (
        "the color of", "the picture of", "a drawing of", "the name of",
        "a box for", "a case for", "spare parts for", "the sticker on",
        "camera lens for", "tracking sticker for", "track light for", "a map of",
        "did you move", "why did you move", "how do you spell", "i don't know",
        "do not look for", "don't follow", "do not keep track of", "what is the price of",
    ),
}
_DETERMINERS = {"the", "my", "your", "a", "an", "any", "some", "that", "this", "it", "them"}


def _features(text):
    words = text.split()
    out = Counter({("word", word): 2.0 for word in words})
    for a, b in zip(words, words[1:]):
        out["pair", a, b] += 2
    for word in words:
        padded = "^" + word + "$"
        for i in range(len(padded) - 2):
            out["trigram", padded[i:i+3]] += .5
    return out


def _normalize(features, idf):
    values = {key: value * idf[key] for key, value in features.items() if key in idf}
    length = sqrt(sum(v * v for v in values.values()))
    return {key: value / length for key, value in values.items()} if length else {}


@lru_cache(maxsize=1)
def _fit():
    examples = [(label, cue, _features(cue)) for label, cues in TRAINING_CUES.items() for cue in cues]
    occurrences = Counter(key for _, _, features in examples for key in features)
    idf = {key: 1 + log((1 + len(examples)) / (1 + n)) for key, n in occurrences.items()}
    rows = [(label, _normalize(features, idf)) for label, _, features in examples]
    starts = {cue.split()[0] for _, cue, _ in examples}
    endings = {cue.split()[-1] for _, cue, _ in examples}
    return idf, rows, starts, endings


def infer_directive(text):
    """Return (find/track, object) if similar commands agree, otherwise abstain."""
    terms = text.split()
    idf, rows, starts, endings = _fit()
    if len(terms) < 3 or terms[0] not in starts:
        return None
    if any(w in {"not", "never", "don't", "can't", "cannot"} for w in terms):
        return None
    best = None
    best_score = 0
    for split in range(2, min(len(terms), 14)):
        if terms[split] not in _DETERMINERS and terms[split-1] not in endings:
            continue
        if terms[split-1] in _DETERMINERS:
            continue
        cue = " ".join(terms[:split])
        vector = _normalize(_features(cue), idf)
        by_class = defaultdict(list)
        for label, sample in rows:
            by_class[label].append(sum(sample.get(feature, 0) * weight for feature, weight in vector.items()))
        # The best neighbor supplies specificity; two examples can support a paraphrase.
        scores = []
        for label, similarities in by_class.items():
            first, second = sorted(similarities, reverse=True)[:2]
            scores.append((.80 * first + .20 * second, label))
        (score, label), (runner_up, _) = sorted(scores, reverse=True)[:2]
        if label == "other" or score < .52 or score - runner_up < .13:
            continue
        # Grammatical evidence that the object description starts here.
        if terms[split] in _DETERMINERS:
            score += .09
        if score > best_score:
            best_score = score
            best = (label, " ".join(terms[split:]))
    return best
