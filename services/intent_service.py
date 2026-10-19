import re
import unicodedata
from calendar import monthrange
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

_SEMESTER_RE = re.compile(r"\b(?:semestre|semester|sem\.?|s)\s*[-:]?\s*([12])\b", re.I)
_ACADEMIC_YEAR_RE = re.compile(r"\b(20\d{2})\s*[-/]\s*(20\d{2})\b")
_MONTHS = {
    "janvier": 1, "january": 1, "fevrier": 2, "february": 2, "mars": 3, "march": 3,
    "avril": 4, "april": 4, "mai": 5, "may": 5, "juin": 6, "june": 6,
    "juillet": 7, "july": 7, "aout": 8, "august": 8, "septembre": 9, "september": 9,
    "octobre": 10, "october": 10, "novembre": 11, "november": 11,
    "decembre": 12, "december": 12,
}
_MONTH_RE = re.compile(
    r"\b(" + "|".join(_MONTHS) + r")\s+(20\d{2})\b|\b(0?[1-9]|1[0-2])\s*[/.-]\s*(20\d{2})\b",
    re.I,
)


def parse_month_period(message: str) -> Optional[tuple[date, date]]:
    """Read a month and year expressed in French/English or as MM/YYYY."""
    decomposed = unicodedata.normalize("NFD", message.lower())
    message = "".join(
        char for char in decomposed if unicodedata.category(char) != "Mn"
    )
    match = _MONTH_RE.search(message)
    if not match:
        return None
    if match.group(1):
        month = _MONTHS[match.group(1).lower()]
        year = int(match.group(2))
    else:
        month = int(match.group(3))
        year = int(match.group(4))
    return date(year, month, 1), date(year, month, monthrange(year, month)[1])

INTENT_PATTERNS = {
    "attendance": re.compile(
        r"\b(?:attendance|presence|présence|absences?|absent(?:e|s)?|"
        r"present(?:e|s)?|presences?)\b",
        re.I,
    ),
    "request_help": re.compile(
        r"\b(?:help me|can you help|could you help|write|draft|prepare|"
        r"aide(?:-moi| moi)?|ecris|écris|ecrire|écrire|redige|rédige|rediger|rédiger|"
        r"preparer|préparer|faire)\b.*"
        r"\b(?:request|letter|complaint|requete|requête|demande|reclamation|réclamation)\b|"
        r"\b(?:my|ma|mon|mes|je n'ai pas|je n’ai pas|je ne trouve pas)\b.*"
        r"\b(?:name|nom|grades?|marks?|scores?|notes?|cc|exams?)\b.*"
        r"\b(?:wrong|incorrect(?:ly)?|misspelled|spelling|missing|absent|unavailable|not there|not correct|"
        r"not\s+(?:the|what|my|mine|available|found|visible|present)|"
        r"isn't|aren't|different|does(?:n't| not)\s+match|"
        r"mal ecrit|mal écrit|faux|fausse|incorrect|absent|manque|pas disponible|"
        r"mal orthographie|mal orthographié|n'est pas|n’est pas|pas celle que|pas ma note)\b|"
        r"\b(?:grades?|marks?|scores?|notes?|cc|exams?)\b.*"
        r"\b(?:wrong|incorrect(?:ly)?|missing|unavailable|not\s+(?:the|what|available|found|visible)|"
        r"different|does(?:n't| not)\s+match|n'est pas|n’est pas)\b|"
        r"\b(?:wrong|incorrect(?:ly)?|misspelled|spelling|missing|unavailable|not correct|mal ecrit|mal écrit|"
        r"faux|fausse|manque|pas disponible)\b.*"
        r"\b(?:name|nom|grades?|marks?|scores?|notes?|cc|exams?)\b|"
        r"\b(?:don't have|do not have|haven't got|have no|i'm missing|je n'ai pas|je n’ai pas|"
        r"je ne trouve pas)\b.*\b(?:grades?|marks?|scores?|notes?|cc|exams?)\b",
        re.I,
    ),
    "grades": re.compile(r"\b(notes?|résultats?|resultats?|grades?|results?|scores?)\b", re.I),
    "average": re.compile(r"\b(moyenne|average|gpa)\b", re.I),
    "validation": re.compile(
        r"\b(valid(?:er|e|é|ée|és|ées)?|réussi(?:e|es|s)?|reussi(?:e|es|s)?|passed|pass(?:ed)?)\b",
        re.I,
    ),
    "failed_courses": re.compile(
        r"\b(rattrap(?:age|er|e|ées|és)?|non\s+valid(?:ée|e|ées|es)?|"
        r"échoué(?:e|es|s)?|echoue(?:e|es|s)?|failed|retake|resit)\b",
        re.I,
    ),
    "payment": re.compile(
        r"pay(er|é|ment)|solde|reste.*payer|combien.*(payer|dois)|balance|tuition|frais|scolarité",
        re.I,
    ),
    "courses": re.compile(
        r"\bcours\b|matières?|matieres?|subjects?|emploi du temps|schedule|planning",
        re.I,
    ),
    "teacher_terms": re.compile(r"\b(enseignants?|professeurs?|profs?|teachers?)\b", re.I),
    "teacher_lookup": re.compile(
        r"\b(?:qui\s+(?:est|enseigne|donne|assure)|quel(?:le)?\s+(?:est\s+)?"
        r"(?:le\s+)?(?:nom|professeur|enseignant)|(?:enseignant|professeur|prof|teacher)"
        r"(?:e)?\s+(?:de|pour|of|for))\b",
        re.I,
    ),
    "announcements": re.compile(
        r"annonce|announcement|règlement|reglement|interieur|intérieur|rules?|policy|note de service",
        re.I,
    ),
    "notifications": re.compile(r"notifications?", re.I),
    "teacher_hours": re.compile(r"(?:mes|my)?\s*heures|hours\s*worked|combien d.?heures", re.I),
    "teacher_subjects": re.compile(
        r"(?:cours|matières?|matieres?)\s+(?:que\s+j['’]enseigne|que\s+je\s+donne)|"
        r"(?:subjects|courses)\s+i\s+teach",
        re.I,
    ),
    "institution_stats": re.compile(r"combien d.?(?:étudiants|etudiants|students|enseignants|teachers)", re.I),
}


@dataclass
class Intent:
    name: str
    entities: dict = field(default_factory=dict)


def _entities(message: str) -> dict:
    semester_match = _SEMESTER_RE.search(message)
    year_match = _ACADEMIC_YEAR_RE.search(message)
    entities = {}
    if semester_match:
        entities["semester"] = semester_match.group(1)
    if year_match:
        entities["academic_year"] = f"{year_match.group(1)}-{year_match.group(2)}"
    return entities


def _teacher_fragment(message: str) -> str:
    patterns = (
        r"\bqui\s+(?:est\s+)?(?:le|la|l['’])?\s*(?:enseignant|professeur|prof|teacher)(?:e)?"
        r"\s+(?:de|pour|of|for)\s+(.+)",
        r"\bqui\s+(?:enseigne|donne|assure)\s+(?:le\s+cours\s+de\s+)?(.+)",
        r"\bquel(?:le)?\s+(?:est\s+)?(?:le\s+)?(?:nom\s+de\s+)?"
        r"(?:l['’]enseignant|l['’]enseignante|du\s+professeur|du\s+prof|"
        r"de\s+l['’]enseignant|de\s+la\s+professeure)\s+(?:de|pour)\s+(.+)",
        r"\bquel(?:le)?\s+(?:est\s+)?(?:le\s+)?(?:professeur|prof|enseignant|teacher)"
        r"(?:e)?\s+(?:de|pour|of|for)\s+(.+)",
        r"\b(?:quels?|quelles?)\s+(?:cours|matières?|matieres?|subjects?)\s+"
        r"(?:enseigne|donne|teach(?:es)?)\s+(?:(?:le|la)\s+)?"
        r"(?:professeur|prof|enseignant|teacher)\s+(.+)",
        r"\b(?:cours|matières?|matieres?|subjects?)\s+(?:de|du|d['’]|for)\s+"
        r"(?:(?:le|la)\s+)?(?:professeur|prof|enseignant|teacher)\s+(.+)",
        r"\b(?:enseignant|professeur|prof|teacher)(?:e)?\s+(?:de|pour|of|for)\s+(.+)",
        r"\b(?:matières?|matieres?|cours|subjects?)\s+(?:de|du|d['’]|for)\s+(.+)",
    )
    for pattern in patterns:
        match = re.search(pattern, message, re.I)
        if match:
            fragment = match.group(1).strip(" ?.!,:;")
            fragment = re.sub(
                r"^(?:la\s+)?(?:matière|matiere|cours)\s+(?:de\s+)?", "", fragment, flags=re.I,
            )
            fragment = re.sub(
                r"^(?:(?:le|la)\s+)?(?:professeur|prof|enseignant|teacher)\s+", "",
                fragment, flags=re.I,
            )
            if fragment.lower() not in {"mon enseignant", "mon professeur", "mes enseignants",
                                        "mes professeurs", "mes profs"}:
                return fragment
    return ""


def classify(message: str) -> Optional[Intent]:
    msg = message.strip()
    entities = _entities(msg)

    if INTENT_PATTERNS["attendance"].search(msg):
        period = parse_month_period(msg)
        if period:
            entities["period_start"] = period[0].isoformat()
            entities["period_end"] = period[1].isoformat()
        return Intent("attendance", entities)

    if INTENT_PATTERNS["request_help"].search(msg):
        return Intent("request_help", entities)

    if INTENT_PATTERNS["payment"].search(msg):
        return Intent("payment", entities)

    if INTENT_PATTERNS["teacher_lookup"].search(msg):
        entities["teacher_fragment"] = _teacher_fragment(msg)
        return Intent("teacher_lookup", entities)

    if INTENT_PATTERNS["failed_courses"].search(msg):
        return Intent("failed_courses", entities)

    if INTENT_PATTERNS["average"].search(msg):
        return Intent("semester_average", entities)

    if INTENT_PATTERNS["validation"].search(msg):
        return Intent("semester_validation", entities)

    if INTENT_PATTERNS["grades"].search(msg):
        return Intent("grades", entities)

    if INTENT_PATTERNS["teacher_hours"].search(msg):
        return Intent("teacher_hours", entities)

    if INTENT_PATTERNS["teacher_subjects"].search(msg):
        return Intent("teacher_subjects", entities)

    if INTENT_PATTERNS["institution_stats"].search(msg):
        return Intent("institution_stats", entities)

    if INTENT_PATTERNS["teacher_terms"].search(msg):
        entities["teacher_fragment"] = _teacher_fragment(msg)
        return Intent("teacher_lookup", entities)

    if INTENT_PATTERNS["courses"].search(msg):
        return Intent("courses", entities)

    if INTENT_PATTERNS["announcements"].search(msg):
        return Intent("announcements", entities)

    if INTENT_PATTERNS["notifications"].search(msg):
        return Intent("notifications", entities)

    return None
