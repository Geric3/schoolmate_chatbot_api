import re
import unicodedata


def _tokens(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFD", text.lower())
    plain = "".join(char for char in normalized if unicodedata.category(char) != "Mn")
    return set(re.findall(r"[a-z]+", plain))


_FRENCH = {
    "alors", "avec", "bonjour", "comment", "dans", "des", "est", "et", "je", "ma",
    "merci", "mes", "mon", "non", "oui", "pour", "que", "qui", "suis", "une",
    "vous", "voudrais", "presence", "absence", "notes", "matiere", "mois", "annee",
    "octobre", "janvier",
}
_ENGLISH = {
    "about", "and", "are", "attendance", "can", "do", "for", "hello", "how", "i",
    "is", "my", "please", "the", "this", "what", "when", "where", "would", "you",
    "absences", "grades", "month", "year", "yes", "no", "present", "october", "january",
}


def detect_language(message: str, fallback: str = "fr") -> str:
    """Detect French or English from the user's words, using a trusted fallback for ambiguity."""
    tokens = _tokens(message)
    french = len(tokens & _FRENCH)
    english = len(tokens & _ENGLISH)
    if french > english:
        return "fr"
    if english > french:
        return "en"
    return fallback if fallback in ("fr", "en") else "fr"
