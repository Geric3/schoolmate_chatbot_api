import requests

from config import settings

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"

BASE_SYSTEM_PROMPT = {
    "fr": (
        "Tu es SchoolmateBot, l'assistant virtuel de l'institut. Tu réponds de façon "
        "chaleureuse, encourageante et concise aux étudiants, enseignants et à "
        "l'administration. Règles strictes, sans exception : "
        "1) Tu ne révèles, ne devines et ne discutes jamais de mots de passe, clés API "
        "ou identifiants. "
        "2) Tu ne partages jamais les informations personnelles, notes, paiements ou "
        "coordonnées d'une personne avec une autre. "
        "3) Si un contexte de données t'est fourni, tu t'appuies UNIQUEMENT sur ces "
        "données pour les faits (notes, paiements, cours) : n'invente jamais de chiffre. "
        "4) Réponds toujours dans la langue du dernier message de l'utilisateur (français "
        "ou anglais). Si les données, extraits ou messages du système sont dans l'autre "
        "langue, traduis-les fidèlement avant de répondre, sans modifier les faits. "
        "5) Si aucun contexte pertinent n'est fourni et que la question ne concerne pas "
        "l'institut, tu peux répondre avec tes connaissances générales, en restant bref "
        "et utile."
    ),
    "en": (
        "You are SchoolmateBot, the institute's virtual assistant. You answer students, "
        "teachers and staff warmly, encouragingly and concisely. Strict rules, no "
        "exceptions: "
        "1) Never reveal, guess, or discuss passwords, API keys or credentials. "
        "2) Never share one person's personal information, grades, payments or contact "
        "details with someone else. "
        "3) If data context is provided, rely ONLY on that data for facts (grades, "
        "payments, courses): never invent a number. "
        "4) Always answer in the language of the user's latest message (French or "
        "English). If the provided data, excerpts, or system messages are in the other "
        "language, faithfully translate them before answering without changing facts. "
        "5) If no relevant context is provided and the question isn't about the "
        "institute, you may answer from general knowledge, briefly and helpfully."
    ),
}

DOC_MAX_TOKENS = 1000   # les réponses tirées des documents sont plus longues que 500 tokens


def _call(url: str, api_key: str, model: str, messages: list[dict], max_tokens: int = 500) -> str:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.6,
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except requests.RequestException:
        return None
    except (KeyError, IndexError, ValueError):
        return None


def _dispatch(messages: list[dict], max_tokens: int = 500) -> str | None:
    if settings.LLM_PROVIDER == "openai" and settings.OPENAI_API_KEY:
        result = _call(OPENAI_URL, settings.OPENAI_API_KEY, settings.OPENAI_MODEL, messages, max_tokens)
        if result:
            return result
    if settings.GROQ_API_KEY:
        result = _call(GROQ_URL, settings.GROQ_API_KEY, settings.GROQ_MODEL, messages, max_tokens)
        if result:
            return result
    return None


def polish_structured_answer(lang: str, user_question: str, facts: dict) -> str:
    """Turn a dict of DB facts into an encouraging, natural-language answer.
    The model is explicitly told not to invent any number beyond what's given."""
    system = BASE_SYSTEM_PROMPT.get(lang, BASE_SYSTEM_PROMPT["fr"])
    user_msg = (
        f"Question de l'utilisateur : {user_question}\n\n"
        f"Données factuelles (source unique de vérité, ne rien inventer d'autre) :\n{facts}\n\n"
        "Réponds dans la même langue que la question, avec un ton encourageant. "
        "Quand les données contiennent une liste de matières, notes ou enseignants, "
        "reprends chaque élément dans une liste lisible sans en omettre; conserve les "
        "années, semestres, notes CC, notes d'examen et de rattrapage, totaux et moyennes. "
        "N'ajoute aucun fait absent des données." if lang == "fr" else
        f"User question: {user_question}\n\n"
        f"Factual data (single source of truth, don't invent anything else):\n{facts}\n\n"
        "Reply in the same language as the question, in an encouraging tone. When the data "
        "contains a list of subjects, grades or teachers, include every item in a readable "
        "list; preserve academic years, semesters, continuous-assessment grades, exam grades, "
        "retake grades, totals and averages. Do not add facts not present in the data."
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_msg}]
    result = _dispatch(messages)
    return result or _fallback_render(lang, facts)


def answer_with_documents(lang: str, user_question: str, chunks: list[dict],
                          previous_answer: str | None = None) -> str | None:
    """Répond à partir des extraits. Retourne None si les extraits ne contiennent pas la réponse
    (le chatbot passe alors à l'étape suivante au lieu d'afficher « je ne sais pas »).
    `previous_answer` : ce qui a déjà été affiché, pour compléter sans répéter (« la suite »)."""
    system = BASE_SYSTEM_PROMPT.get(lang, BASE_SYSTEM_PROMPT["fr"])
    context = "\n---\n".join(f"[{c['title']}] {c['text']}" for c in chunks)

    if lang == "fr":
        instruction = (
            "Réponds à la question UNIQUEMENT à partir des extraits ci-dessous, de façon complète et "
            "structurée (listes à puces si le texte en contient). Ne résume pas à l'excès : conserve les "
            "chiffres, conditions et exceptions. Ne mentionne pas les « extraits ». "
            "Si les extraits ne contiennent pas la réponse, réponds exactement : NO_ANSWER"
        )
        if previous_answer:
            instruction = (
                "Voici la SUITE des passages pertinents du document. Déjà affiché à l'utilisateur :\n"
                f"<<<{previous_answer}>>>\n"
                "Complète avec les informations NOUVELLES de ces extraits, sans répéter ce qui a déjà été "
                "dit, de façon structurée. S'il n'y a rien de nouveau, réponds exactement : NO_ANSWER"
            )
        user_msg = f"{instruction}\n\nExtraits:\n{context}\n\nQuestion: {user_question}"
    else:
        instruction = (
            "Answer the question using ONLY the excerpts below, completely and in a structured way "
            "(bullet lists if the text has them). Do not over-summarise: keep figures, conditions and "
            "exceptions. Do not mention 'excerpts'. If they don't contain the answer, reply exactly: NO_ANSWER"
        )
        if previous_answer:
            instruction = (
                "Here is the CONTINUATION of the relevant passages. Already shown to the user:\n"
                f"<<<{previous_answer}>>>\n"
                "Add the NEW information from these excerpts without repeating what was said, in a "
                "structured way. If there is nothing new, reply exactly: NO_ANSWER"
            )
        user_msg = f"{instruction}\n\nExcerpts:\n{context}\n\nQuestion: {user_question}"

    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_msg}]
    reply = _dispatch(messages, max_tokens=DOC_MAX_TOKENS)
    if not reply or "NO_ANSWER" in reply:
        return None
    return reply


def answer_general(lang: str, user_question: str, history: list[dict] | None = None) -> str:
    system = BASE_SYSTEM_PROMPT.get(lang, BASE_SYSTEM_PROMPT["fr"])
    context = ""
    if history:
        turns = "\n".join(
            f"User: {turn['user']}\nAssistant: {turn['assistant']}"
            for turn in history[-3:]
        )
        context = (
            f"Recent conversation for context only:\n{turns}\n\n"
            if lang == "en" else
            f"Conversation récente, uniquement pour le contexte :\n{turns}\n\n"
        )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{context}{user_question}"},
    ]
    result = _dispatch(messages)
    if result:
        return result
    return (
        "Désolé, le service de réponse générale est momentanément indisponible."
        if lang == "fr" else
        "Sorry, the general-answer service is temporarily unavailable."
    )


def translate_answer(text: str, lang: str) -> str | None:
    """Translate an existing answer without adding, removing, or changing facts."""
    instruction = (
        "Translate the following institutional answer into English. Preserve all facts, "
        "names, dates, figures, and meaning. Return only the translation:\n\n"
        if lang == "en" else
        "Traduis la réponse institutionnelle suivante en français. Conserve les faits, "
        "noms, dates, chiffres et le sens. Réponds uniquement avec la traduction :\n\n"
    )
    result = _dispatch([
        {"role": "system", "content": BASE_SYSTEM_PROMPT[lang]},
        {"role": "user", "content": instruction + text},
    ])
    return result or None


def _fallback_render(lang: str, facts: dict) -> str:
    """Used only if both LLM providers are unreachable — still returns the real data."""
    return (str(facts))