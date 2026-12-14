import re
import unicodedata
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException

from db import get_connection
from models import ChatRequest, ChatResponse
from security import AuthContext, get_auth_context
from services import (
    context_builder as cb,
)
from services import (
    continuation_service,
    conversation_service,
    faq_service,
    intent_service,
    language_service,
    llm_service,
    moderation,
    rag_service,
)

router = APIRouter()

# Intentions liées aux données propres à l'utilisateur : elles passent avant le RAG/FAQ.
PERSONAL_INTENTS = {
    "attendance", "grades", "failed_courses", "semester_average", "semester_validation", "payment",
    "courses", "teacher_lookup", "notifications", "teacher_hours", "teacher_subjects",
}
BATCH_SIZE = 4               # passages de document affichés par réponse
MAX_RELEVANT_CHUNKS = 12     # passages pertinents conservés (le reste alimente « la suite »)
ATTENDANCE_BATCH_SIZE = 8
RESPONSE_PAGE_SIZE = 1800


def _reading_order(chunks: list[dict]) -> list[dict]:
    """Remet les passages dans l'ordre du document pour que la réponse se lise naturellement."""
    return sorted(chunks, key=lambda c: (c.get("doc_id") or 0, c.get("chunk_index") or 0))


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, ctx: AuthContext = Depends(get_auth_context)):
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Empty message.")

    with get_connection(ctx.db_name) as conn:
        state = conversation_service.get_state(conn, ctx.role, ctx.user_id)
        lang = language_service.detect_language(message, state.get("lang", ctx.lang))
        state["lang"] = lang

        # --- 1. Hard safety checks, before touching anything else ---
        own_student_number = None
        student = None
        if ctx.role == "student":
            student = cb.get_student_profile(conn, ctx.user_id)
            own_student_number = student["student_number"] if student else None

        refusal = moderation.check_password_request(message, lang) or \
            moderation.check_cross_student_request(message, ctx.role, own_student_number, lang)
        if refusal:
            faq_service.log_interaction(conn, ctx.user_id, message, refusal)
            return ChatResponse(response=refusal, source="blocked")

        # --- 1b. L'utilisateur répond « oui / non » à « voulez-vous la suite ? » ---
        pending = continuation_service.get_pending(conn, ctx.role, ctx.user_id)
        if pending:
            if continuation_service.is_affirmative(message):
                reply = _continue_document_answer(conn, ctx, lang, pending)
                return _finish(conn, ctx, state, lang, message, reply, "documents")
            continuation_service.clear_pending(conn, ctx.role, ctx.user_id)
            if continuation_service.is_negative(message):
                reply = continuation_service.DECLINED[lang]
                return _finish(conn, ctx, state, lang, message, reply, "documents")
            # sinon : c'est une nouvelle question, on poursuit normalement

        intent = intent_service.classify(message)
        flow = state.get("flow") or {}
        if flow.get("action") == "text_more":
            if continuation_service.is_affirmative(message):
                source = flow.get("source", "structured_data")
                reply = _continue_text_answer(state, lang, flow)
                return _finish(conn, ctx, state, lang, message, reply, source)
            if continuation_service.is_negative(message):
                source = flow.get("source", "structured_data")
                state.pop("flow", None)
                return _finish(
                    conn, ctx, state, lang, message, continuation_service.DECLINED[lang],
                    source,
                )
            state.pop("flow", None)

        if flow.get("action") == "attendance_more":
            if continuation_service.is_affirmative(message):
                reply = _continue_attendance(conn, student, state, lang, flow)
                return _finish(conn, ctx, state, lang, message, reply, "structured_data")
            if continuation_service.is_negative(message):
                state.pop("flow", None)
                return _finish(
                    conn, ctx, state, lang, message, continuation_service.DECLINED[lang],
                    "structured_data",
                )
            state.pop("flow", None)

        if flow.get("action") == "attendance_period" and ctx.role == "student":
            period = intent_service.parse_month_period(message)
            if period:
                reply = _answer_attendance(
                    conn, student, state, lang, period[0].isoformat(), period[1].isoformat(),
                )
                return _finish(conn, ctx, state, lang, message, reply, "structured_data")
            if intent and intent.name != "attendance":
                state.pop("flow", None)
            else:
                reply = _attendance_period_prompt(lang)
                return _finish(conn, ctx, state, lang, message, reply, "structured_data")

        if flow.get("action") == "student_request" and ctx.role == "student":
            if intent and intent.name not in ("request_help",):
                state.pop("flow", None)
            else:
                reply = _continue_student_request(conn, state, lang, message, student)
                return _finish(conn, ctx, state, lang, message, reply, "structured_data")

        # --- 2. Resolve authenticated, live user data before general knowledge ---
        effective_message = message
        history = state.get("history", [])
        if not intent and history and len(message.split()) <= 12:
            effective_message = f"{history[-1]['user']}\n{message}"
            contextual_intent = intent_service.classify(effective_message)
            has_new_filter = bool(
                contextual_intent
                and {"semester", "academic_year", "period_start"} & contextual_intent.entities.keys()
            )
            if (
                contextual_intent and contextual_intent.name in PERSONAL_INTENTS
                and has_new_filter
            ):
                intent = contextual_intent

        if intent and intent.name == "request_help" and ctx.role == "student":
            state["flow"] = _start_student_request(message)
            reply = _student_request_reply(conn, state, lang, student)
            return _finish(conn, ctx, state, lang, message, reply, "structured_data")

        if intent and intent.name == "attendance" and ctx.role == "student" and not student:
            answer = (
                "Je ne trouve pas votre dossier étudiant pour consulter ces informations."
                if lang == "fr" else
                "I couldn't find your student profile to look up this information."
            )
            return _finish(conn, ctx, state, lang, message, answer, "structured_data")

        answer, source = None, None
        personal = bool(
            intent and intent.name in PERSONAL_INTENTS
            and (intent.name != "attendance" or ctx.role == "student")
        )
        if personal and ctx.role == "student" and student:
            if intent.name == "attendance":
                period = intent.entities.get("period_start")
                if not period:
                    state["flow"] = {"action": "attendance_period"}
                    reply = _attendance_period_prompt(lang)
                    return _finish(conn, ctx, state, lang, message, reply, "structured_data")
                answer = _answer_attendance(
                    conn, student, state, lang, period, intent.entities["period_end"],
                )
                source = "structured_data"
            else:
                answer, source = _handle_student_intent(
                    conn, intent, effective_message, lang, student,
                )
        elif personal and ctx.role == "teacher":
            answer, source = _handle_teacher_intent(conn, intent, effective_message, lang, ctx)
        elif intent and ctx.role in ("admin", "university"):
            answer, source = _handle_admin_intent(conn, intent, effective_message, lang)

        # --- 3. Institution documents are searched before FAQ/general Groq answers ---
        if not answer and not personal:
            ranked = rag_service.search_documents(
                conn, ctx.db_name, effective_message, top_k=MAX_RELEVANT_CHUNKS,
            )
            if ranked:
                first, rest = ranked[:BATCH_SIZE], ranked[BATCH_SIZE:]
                doc_answer = llm_service.answer_with_documents(
                    lang, effective_message, _reading_order(first),
                )
                if doc_answer:
                    answer, source = doc_answer, "documents"
                    if rest:
                        continuation_service.save_pending(
                            conn, ctx.role, ctx.user_id, effective_message,
                            [c["id"] for c in rest], doc_answer,
                        )
                        answer = f"{doc_answer}\n\n{continuation_service.FOLLOWUP[lang]}"

        # Announcements are live database records; use them only when no matching
        # document passage answered the question, rather than returning unrelated latest items.
        if not answer and intent and intent.name == "announcements":
            answer, source = _handle_announcements(conn, ctx, effective_message, lang)

        if not answer and intent and ctx.role == "teacher" and not personal:
            answer, source = _handle_teacher_intent(conn, intent, effective_message, lang, ctx)

        # --- 4. Local FAQ table ---
        if not answer:
            faq_hit = faq_service.find_best_faq(
                conn, ctx.db_name, effective_message, lang,
            )
            if faq_hit:
                faq_lang = faq_hit.get("lang")
                if faq_lang not in ("fr", "en"):
                    faq_lang = language_service.detect_language(faq_hit["answer"], lang)
                if faq_lang != lang:
                    answer = llm_service.translate_answer(faq_hit["answer"], lang)
                    if not answer:
                        answer = (
                            "Désolé, je ne peux pas traduire cette réponse pour le moment."
                            if lang == "fr" else
                            "Sorry, I can't translate this answer right now."
                        )
                else:
                    answer = faq_hit["answer"]
                source = "faq"

        # --- 5. General LLM fallback (out-of-scope or nothing matched) ---
        if not answer:
            answer = llm_service.answer_general(lang, effective_message, history)
            source = "llm_general"
            # Keep a record so admin can review and turn recurring gaps into FAQs
            faq_service.log_unanswered(conn, message, answer)

        if source != "documents":
            answer = _paginate_answer(state, answer, lang, source)
        return _finish(conn, ctx, state, lang, message, answer, source)


def _finish(conn, ctx, state, lang, message, answer, source) -> ChatResponse:
    state["lang"] = lang
    history = state.get("history", [])
    history.append({"user": message, "assistant": answer})
    state["history"] = history[-conversation_service.MAX_HISTORY_TURNS:]
    conversation_service.save_state(conn, ctx.role, ctx.user_id, state)
    faq_service.log_interaction(conn, ctx.user_id, message, answer)
    return ChatResponse(response=answer, source=source)


def _attendance_period_prompt(lang: str) -> str:
    return (
        "Avec plaisir ! Pour quelle période souhaitez-vous consulter votre rapport de "
        "présence ? Indiquez un mois et une année, par exemple « octobre 2026 » ou "
        "« janvier 2027 »."
        if lang == "fr" else
        "Of course! Which period would you like to see in your attendance report? "
        "Please give a month and year, for example “October 2026” or “January 2027”."
    )


def _paginate_answer(state, answer, lang, source):
    if len(answer) <= RESPONSE_PAGE_SIZE:
        return answer
    pages = _split_long_response(answer)
    if len(pages) < 2:
        return answer
    state["flow"] = {"action": "text_more", "remaining": pages[1:], "source": source}
    return f"{pages[0]}\n\n{continuation_service.FOLLOWUP[lang]}"


def _split_long_response(text):
    lines = []
    for line in text.splitlines():
        if len(line) <= RESPONSE_PAGE_SIZE:
            lines.append(line)
            continue
        current = ""
        for word in line.split():
            if current and len(current) + len(word) + 1 > RESPONSE_PAGE_SIZE:
                lines.append(current)
                current = ""
            current = f"{current} {word}".strip()
        if current:
            lines.append(current)

    pages = []
    current = ""
    for line in lines:
        candidate = f"{current}\n{line}" if current else line
        if current and len(candidate) > RESPONSE_PAGE_SIZE:
            pages.append(current)
            current = line
        else:
            current = candidate
    if current:
        pages.append(current)
    return pages


def _continue_text_answer(state, lang, flow):
    remaining = flow.get("remaining", [])
    if not remaining:
        state.pop("flow", None)
        return continuation_service.NO_MORE[lang]
    answer = remaining.pop(0)
    if remaining:
        answer = f"{answer}\n\n{continuation_service.FOLLOWUP[lang]}"
    else:
        state.pop("flow", None)
    return answer


def _period_label(period_start: str, lang: str) -> str:
    period = datetime.strptime(period_start, "%Y-%m-%d")
    months = (
        ("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
         "septembre", "octobre", "novembre", "décembre")
        if lang == "fr" else
        ("January", "February", "March", "April", "May", "June", "July", "August",
         "September", "October", "November", "December")
    )
    month = months[period.month - 1]
    return f"{month} {period.year}"


def _answer_attendance(conn, student, state, lang, period_start, period_end, offset=0):
    if not student:
        state.pop("flow", None)
        return (
            "Je ne trouve pas votre dossier étudiant pour consulter ces informations."
            if lang == "fr" else
            "I couldn't find your student profile to look up this information."
        )
    report = cb.get_student_attendance(
        conn, student, period_start, period_end, offset, ATTENDANCE_BATCH_SIZE,
    )
    if not report["total"]:
        state.pop("flow", None)
        return (
            f"Je n'ai trouvé aucune séance avec un relevé de présence pour "
            f"{_period_label(period_start, lang)}."
            if lang == "fr" else
            f"I couldn't find any sessions with an attendance record for "
            f"{_period_label(period_start, lang)}."
        )

    state["flow"] = {
        "action": "attendance_more" if report["has_more"] else None,
        "period_start": period_start,
        "period_end": period_end,
        "offset": report["next_offset"],
        "total": report["total"],
        "present_count": report["present_count"],
    }
    if not report["has_more"]:
        state.pop("flow", None)
    return _render_attendance_report(report, period_start, lang)


def _render_attendance_report(report, period_start, lang):
    if lang == "fr":
        lines = [
            f"Voici votre rapport de présence pour {_period_label(period_start, lang)} :",
            (
                f"Présences confirmées : {report['present_count']} · "
                f"Absences ou présences non confirmées : {report['unconfirmed_count']} · "
                f"Total des séances : {report['total']}."
            ),
        ]
    else:
        lines = [
            f"Here is your attendance report for {_period_label(period_start, lang)}:",
            (
                f"Confirmed attendance: {report['present_count']} · "
                f"Absences or unconfirmed attendance: {report['unconfirmed_count']} · "
                f"Total sessions: {report['total']}."
            ),
        ]
    for row in report["rows"]:
        session_date = row["session_date"]
        if hasattr(session_date, "strftime"):
            session_date = session_date.strftime("%d/%m/%Y" if lang == "fr" else "%Y-%m-%d")
        elif isinstance(session_date, str):
            session_date = datetime.strptime(session_date[:10], "%Y-%m-%d").strftime(
                "%d/%m/%Y" if lang == "fr" else "%Y-%m-%d"
            )
        time = str(row["start_time"])[:5]
        confirmed = bool(row["confirmed_by_student"]) or bool(row["confirmed_by_teacher"])
        if lang == "fr":
            status = "présence confirmée" if confirmed else "absence / présence non confirmée"
            lines.append(f"• {session_date} à {time} — {row['subject_name']} : {status}.")
        else:
            status = "attendance confirmed" if confirmed else "absence / attendance unconfirmed"
            lines.append(f"• {session_date} at {time} — {row['subject_name']}: {status}.")
    if report["has_more"]:
        lines.extend(("", continuation_service.FOLLOWUP[lang]))
    return "\n".join(lines)


def _continue_attendance(conn, student, state, lang, flow):
    if not student:
        state.pop("flow", None)
        return (
            "Je ne trouve pas votre dossier étudiant pour poursuivre ce rapport."
            if lang == "fr" else
            "I couldn't find your student profile to continue this report."
        )
    report = cb.get_student_attendance(
        conn, student, flow["period_start"], flow["period_end"],
        flow["offset"], ATTENDANCE_BATCH_SIZE,
    )
    if not report["rows"]:
        state.pop("flow", None)
        return continuation_service.NO_MORE[lang]
    flow["offset"] = report["next_offset"]
    if not report["has_more"]:
        state.pop("flow", None)
    return _render_attendance_report(report, flow["period_start"], lang)


def _start_student_request(message):
    generic_request = re.search(
        r"\b(?:help me write|help me prepare|write me|draft|prepare|"
        r"ecris moi|écris-moi|ecrire|écrire|redige moi|rédige-moi|rediger|rédiger|"
        r"aide-moi à rédiger|aide moi a rediger)\b",
        message,
        re.I,
    )
    has_issue = bool(re.search(
        r"\b(?:name|nom|grades?|marks?|scores?|notes?|exam|examen|"
        r"ca|continuous assessment|problem|probleme|problème)\b",
        message,
        re.I,
    ))
    issue = "" if generic_request and not has_issue else message
    grade_issue = bool(re.search(
        r"\b(?:grades?|marks?|scores?|notes?|exam|examen|ca|continuous assessment)\b",
        issue,
        re.I,
    ))
    subject = _extract_subject(issue) if grade_issue else ""
    return {
        "action": "student_request",
        "issue": issue,
        "kind": "grade" if grade_issue else "general",
        "subject": subject,
        "corrected_name": "",
    }


def _extract_subject(text):
    match = re.search(
        r"\b(?:in|for|on|about|dans|pour|de|mati[eè]re de|cours de)\s+"
        r"(?:the\s+|la\s+|le\s+|l['’])?([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9 &'’-]{1,70})",
        text,
        re.I,
    )
    if not match:
        return ""
    subject = re.split(
        r"\b(?:and|but|because|where|which|mais|car|parce que|qui|dont)\b",
        match.group(1),
        maxsplit=1,
        flags=re.I,
    )[0].strip(" .,;:!?")
    subject = re.split(
        r"\b(?:is|are|was|were|isn't|aren't|not|missing|unavailable|"
        r"incorrect|wrong|manque|absent|pas disponible|n'est pas|n’est pas)\b",
        subject,
        maxsplit=1,
        flags=re.I,
    )[0].strip(" .,;:!?")
    return subject if subject.lower() not in {"my grade", "mes notes", "la matiere", "the course"} else ""


def _is_name_issue(issue):
    return bool(re.search(r"\b(?:name|nom)\b", issue, re.I))


def _has_name_correction(issue):
    return bool(re.search(
        r"\b(?:should be|should read|correct spelling|correct name|spelled|"
        r"must be|doit être|doit etre|s'écrit|s’ecrit|orthographe correcte)\b",
        issue,
        re.I,
    ))


def _request_missing(flow, student):
    missing = []
    if not flow.get("issue"):
        missing.append("issue")
    if flow.get("kind") == "grade" and not flow.get("subject"):
        missing.append("subject")
    if _is_name_issue(flow.get("issue", "")) and not (
        flow.get("corrected_name") or _has_name_correction(flow["issue"])
    ):
        missing.append("corrected_name")
    if not (student or {}).get("speciality_field") and not (student or {}).get("field_of_study"):
        missing.append("specialty")
    if not (student or {}).get("level"):
        missing.append("level")
    return missing


def _student_request_reply(conn, state, lang, student):
    flow = state["flow"]
    missing = _request_missing(flow, student)
    if missing:
        prompts = {
            "issue": (
                "décris brièvement le problème, la matière et ce que tu souhaites faire vérifier"
                if lang == "fr" else
                "briefly describe the problem, the subject, and what you would like checked"
            ),
            "subject": "le nom de la matière concernée" if lang == "fr" else "the subject name",
            "corrected_name": (
                "l'orthographe exacte de ton nom" if lang == "fr" else "the correct spelling of your name"
            ),
            "specialty": "ta spécialité" if lang == "fr" else "your specialty",
            "level": "ton niveau" if lang == "fr" else "your level",
        }
        details = "; ".join(prompts[key] for key in missing)
        if lang == "fr":
            profile = student or {}
            known = []
            if profile.get("speciality_field") or profile.get("field_of_study"):
                known.append(
                    f"spécialité : {profile.get('speciality_field') or profile.get('field_of_study')}"
                )
            if profile.get("level"):
                known.append(f"niveau : {profile['level']}")
            known_text = (
                f" J'ai déjà retrouvé dans ton dossier {', '.join(known)}."
                if known else ""
            )
            return (
                f"Bien sûr, je vais t'aider à préparer une demande claire.{known_text} "
                f"Pour la compléter, indique {details}. Tu peux tout préciser dans un seul "
                "message ou répondre en plusieurs messages."
            )
        profile = student or {}
        known = []
        if profile.get("speciality_field") or profile.get("field_of_study"):
            known.append(
                f"specialty: {profile.get('speciality_field') or profile.get('field_of_study')}"
            )
        if profile.get("level"):
            known.append(f"level: {profile['level']}")
        known_text = (
            f" I already found in your profile: {', '.join(known)}."
            if known else ""
        )
        return (
            f"Of course, I can help you prepare a clear request.{known_text} "
            f"To complete it, please provide {details}. You can send everything in "
            "one message or reply over several messages."
        )

    profile = student or {}
    academic_year = _current_academic_year()
    relevant_grades = []
    if flow["kind"] == "grade" and flow.get("subject") and profile.get("id"):
        grades = cb.get_student_grades(conn, profile["id"], academic_year=academic_year)
        target = _normalized(flow["subject"])
        relevant_grades = [
            grade for grade in grades
            if target in _normalized(grade["subject"]) or _normalized(grade["subject"]) in target
        ]
    display_name = " ".join(
        part for part in (profile.get("firstname"), profile.get("lastname")) if part
    ).strip()
    specialty = profile.get("speciality_field") or profile.get("field_of_study") or ""
    level = profile.get("level") or ""
    issue = flow["issue"]
    if flow.get("corrected_name"):
        issue = f"{issue} Correct spelling supplied: {flow['corrected_name']}."

    if lang == "fr":
        record_note = ""
        if relevant_grades:
            values = "; ".join(
                f"{grade['subject']}: CC {grade['continuous_score']}, examen {grade['exam_score']}"
                for grade in relevant_grades
            )
            record_note = f"\nDans les données consultées pour {academic_year}, le relevé indique : {values}."
        elif flow["kind"] == "grade" and flow.get("subject") and profile.get("id"):
            record_note = (
                f"\nJe n'ai trouvé aucun relevé de note enregistré pour cette matière dans "
                f"les données consultées pour {academic_year}."
            )
        draft = (
            "Bonjour,\n\n"
            f"Je m'appelle {display_name or '[Nom et prénom]'} et je suis étudiant(e)"
            f"{f' en {specialty}' if specialty else ''}"
            f"{f', niveau {level}' if level else ''} "
            f"pour l'année académique {academic_year}.\n\n"
            f"Je vous écris au sujet de la situation suivante : {issue}."
            f"{record_note}\n\n"
            "Je vous serais reconnaissant(e) de bien vouloir vérifier mon dossier et de "
            "m'indiquer la marche à suivre. Merci par avance pour votre aide.\n\n"
            "Cordialement,\n"
            f"{display_name or '[Nom et prénom]'}"
        )
        response = "Voici un brouillon que tu peux adapter avant de l'envoyer :\n\n" + draft
    else:
        record_note = ""
        if relevant_grades:
            values = "; ".join(
                f"{grade['subject']}: CA {grade['continuous_score']}, exam {grade['exam_score']}"
                for grade in relevant_grades
            )
            record_note = f"\nThe record I found for {academic_year} shows: {values}."
        elif flow["kind"] == "grade" and flow.get("subject") and profile.get("id"):
            record_note = (
                f"\nI couldn't find a grade record for this subject in the data checked "
                f"for {academic_year}."
            )
        draft = (
            "Dear Sir/Madam,\n\n"
            f"My name is {display_name or '[Full name]'} and I am a student"
            f"{f' in {specialty}' if specialty else ''}"
            f"{f', level {level}' if level else ''} "
            f"for the {academic_year} academic year.\n\n"
            f"I am writing regarding the following matter: {issue}."
            f"{record_note}\n\n"
            "I would be grateful if you could review my record and advise me on the "
            "next steps. Thank you in advance for your assistance.\n\n"
            "Yours faithfully,\n"
            f"{display_name or '[Full name]'}"
        )
        response = "Here is a draft you can adapt before sending it:\n\n" + draft
    state.pop("flow", None)
    return response


def _continue_student_request(conn, state, lang, message, student):
    flow = state["flow"]
    missing = _request_missing(flow, student)
    if "issue" in missing:
        flow["issue"] = message
        flow["kind"] = (
            "grade" if re.search(
                r"\b(?:grades?|marks?|scores?|notes?|exam|examen|ca)\b", message, re.I,
            ) else "general"
        )
        flow["subject"] = _extract_subject(message) if flow["kind"] == "grade" else ""
    elif "subject" in missing:
        flow["subject"] = _extract_subject(message) or message.strip(" .,!?:;")
    elif "corrected_name" in missing:
        flow["corrected_name"] = message.strip()
    else:
        flow["issue"] = f"{flow.get('issue', '')}\n{message}".strip()
    return _student_request_reply(conn, state, lang, student)


def _normalized(text):
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def _current_academic_year():
    now = datetime.now()
    start_year = now.year if now.month >= 8 else now.year - 1
    return f"{start_year}-{start_year + 1}"


# ---------------------------------------------------------------------------
# Suite d'une réponse tirée des documents
# ---------------------------------------------------------------------------

def _continue_document_answer(conn, ctx, lang, pending) -> str:
    ids = pending["chunk_ids"]
    batch_ids, remaining = ids[:BATCH_SIZE], ids[BATCH_SIZE:]
    chunks = rag_service.get_chunks_by_ids(conn, batch_ids)

    answer = None
    if chunks:
        answer = llm_service.answer_with_documents(
            lang, pending["question"], _reading_order(chunks), previous_answer=pending["last_answer"])

    if not answer:
        continuation_service.clear_pending(conn, ctx.role, ctx.user_id)
        return continuation_service.NO_MORE[lang]

    if remaining:
        shown = (pending["last_answer"] + "\n" + answer)[-1500:]
        continuation_service.save_pending(conn, ctx.role, ctx.user_id, pending["question"], remaining, shown)
        return f"{answer}\n\n{continuation_service.FOLLOWUP[lang]}"

    continuation_service.clear_pending(conn, ctx.role, ctx.user_id)
    return answer


# ---------------------------------------------------------------------------
# Intent handlers
# ---------------------------------------------------------------------------

def _handle_student_intent(conn, intent, message, lang, student):
    name = intent.name

    if name == "grades":
        grades = cb.get_student_grades(
            conn, student["id"], intent.entities.get("semester"),
            intent.entities.get("academic_year"),
        )
        if not grades:
            msg = ("Aucune note n'est encore enregistrée pour vous." if lang == "fr"
                   else "No grades are recorded for you yet.")
            return msg, "structured_data"
        return llm_service.polish_structured_answer(lang, message, {"grades": grades}), "structured_data"

    if name in ("semester_average", "semester_validation"):
        year = intent.entities.get("academic_year") or student["academic_year"]
        summaries = cb.get_semester_summaries(
            conn, student["id"], year, intent.entities.get("semester"),
        )
        if not summaries:
            msg = ("Aucune note n'est encore enregistrée pour cette période."
                   if lang == "fr" else "No grades are recorded for this period yet.")
            return msg, "structured_data"
        key = "semester_averages" if name == "semester_average" else "semester_validation"
        return llm_service.polish_structured_answer(lang, message, {key: summaries}), "structured_data"

    if name == "failed_courses":
        grades = cb.get_student_grades(
            conn, student["id"], intent.entities.get("semester"),
            intent.entities.get("academic_year"),
        )
        failed = [grade for grade in grades
                  if grade["total_on_100"] is not None and not grade["passed"]]
        if not failed:
            msg = ("Vous n'avez aucune matière à rattraper parmi les notes enregistrées."
                   if lang == "fr" else "You have no subjects to retake among the recorded grades.")
            return msg, "structured_data"
        return llm_service.polish_structured_answer(
            lang, message, {"subjects_to_retake": failed},
        ), "structured_data"

    if name == "semester_validation":
        semester = intent.entities.get("semester") or "1"
        result = cb.get_semester_validation(conn, student["id"], semester, student["academic_year"])
        return llm_service.polish_structured_answer(lang, message, result), "structured_data"

    if name == "payment":
        summary = cb.get_payment_summary(conn, student)
        return llm_service.polish_structured_answer(lang, message, summary), "structured_data"

    if name == "courses":
        courses = cb.get_student_courses(
            conn, student, intent.entities.get("semester"), intent.entities.get("academic_year"),
        )
        if not courses:
            msg = ("Aucune matière n'a été trouvée pour cette période."
                   if lang == "fr" else "No subjects were found for this period.")
            return msg, "structured_data"
        return llm_service.polish_structured_answer(lang, message, {"courses": courses}), "structured_data"

    if name == "teacher_lookup":
        details = cb.get_student_teacher_subjects(
            conn, student, intent.entities.get("teacher_fragment"),
            intent.entities.get("semester"), intent.entities.get("academic_year"),
        )
        if not details:
            msg = ("Je n'ai trouvé aucun enseignant ou cours correspondant dans votre programme."
                   if lang == "fr" else
                   "I couldn't find a matching teacher or subject in your programme.")
            return msg, "structured_data"
        return llm_service.polish_structured_answer(
            lang, message, {"teachers_and_subjects": details},
        ), "structured_data"

    if name == "notifications":
        notifs = cb.get_notifications(conn, student["id"])
        return llm_service.polish_structured_answer(lang, message, {"notifications": notifs}), "structured_data"

    return None, None


def _handle_teacher_intent(conn, intent, message, lang, ctx: AuthContext):
    name = intent.name
    teacher = cb.get_teacher_profile(conn, ctx.user_id)
    if not teacher:
        return None, None

    if name in ("teacher_subjects", "courses"):
        subjects = cb.get_teacher_subjects(
            conn, ctx.user_id, intent.entities.get("academic_year"),
            intent.entities.get("semester"),
        )
        return llm_service.polish_structured_answer(lang, message, {"subjects": subjects}), "structured_data"

    if name == "teacher_hours":
        now = datetime.now()
        # best-effort academic year guess: adjust if your school year starts in a different month
        academic_year = f"{now.year}-{now.year + 1}" if now.month >= 8 else f"{now.year - 1}-{now.year}"
        hours = cb.get_teacher_monthly_hours(conn, ctx.user_id, now.month, academic_year)
        return llm_service.polish_structured_answer(lang, message, hours), "structured_data"

    return None, None


def _handle_admin_intent(conn, intent, message, lang):
    if intent.name == "institution_stats":
        stats = cb.get_institution_stats(conn)
        return llm_service.polish_structured_answer(lang, message, stats), "structured_data"
    return None, None


def _handle_announcements(conn, ctx, message, lang):
    audience = "students" if ctx.role == "student" else ("teachers" if ctx.role == "teacher" else "all")
    items = cb.get_announcements(conn, audience=audience)
    if items:
        return llm_service.polish_structured_answer(lang, message, {"announcements": items}), "structured_data"
    chunks = rag_service.search_documents(conn, ctx.db_name, message)
    if chunks:
        ans = llm_service.answer_with_documents(lang, message, _reading_order(chunks))
        if ans:
            return ans, "documents"
    return None, None