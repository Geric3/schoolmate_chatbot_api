import json
import logging

log = logging.getLogger(__name__)

STATE_TTL_MINUTES = 30
MAX_HISTORY_TURNS = 4
MAX_TEXT_LENGTH = 2000


def get_state(conn, role: str, user_id: int) -> dict:
    with conn.cursor() as cur:
        cur.execute(
            """SELECT state_json FROM chatbot_conversation_state
               WHERE role = %s AND user_id = %s
                 AND updated_at >= (NOW() - INTERVAL %s MINUTE)""",
            (role, user_id, STATE_TTL_MINUTES),
        )
        row = cur.fetchone()
    if not row:
        return {"history": []}
    try:
        state = json.loads(row["state_json"])
        if not isinstance(state, dict):
            return {"history": []}
        history = state.get("history", [])
        if not isinstance(history, list):
            log.warning("Invalid conversation history for %s/%s; ignoring it", role, user_id)
            history = []
        state["history"] = [
            {"user": str(turn.get("user", "")), "assistant": str(turn.get("assistant", ""))}
            for turn in history
            if isinstance(turn, dict)
        ][-MAX_HISTORY_TURNS:]
        if not isinstance(state.get("flow"), dict):
            state.pop("flow", None)
        return state
    except (TypeError, ValueError) as exc:
        log.warning("Invalid chatbot conversation state for %s/%s: %s", role, user_id, exc)
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM chatbot_conversation_state WHERE role = %s AND user_id = %s",
                (role, user_id),
            )
        return {"history": []}


def save_state(conn, role: str, user_id: int, state: dict) -> None:
    history = state.get("history", [])
    state["history"] = [
        {
            "user": str(turn.get("user", ""))[-MAX_TEXT_LENGTH:],
            "assistant": str(turn.get("assistant", ""))[-MAX_TEXT_LENGTH:],
        }
        for turn in history[-MAX_HISTORY_TURNS:]
        if isinstance(turn, dict)
    ]
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO chatbot_conversation_state (role, user_id, state_json, updated_at)
               VALUES (%s, %s, %s, NOW())
               ON DUPLICATE KEY UPDATE state_json = VALUES(state_json), updated_at = NOW()""",
            (role, user_id, json.dumps(state, ensure_ascii=False)),
        )
