from services.context_builder import get_student_attendance


class Cursor:
    def __init__(self):
        self.queries = []
        self.params = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def execute(self, query, params):
        self.queries.append(query)
        self.params.append(params)

    def fetchone(self):
        return {"total": 1, "present_count": 1}

    def fetchall(self):
        return [{
            "session_id": 9,
            "session_date": "2026-10-05",
            "start_time": "08:00:00",
            "subject_name": "Accounting",
            "confirmed_by_student": 1,
            "confirmed_by_teacher": 0,
        }]


class Connection:
    def __init__(self):
        self.fake_cursor = Cursor()

    def cursor(self):
        return self.fake_cursor


def test_attendance_is_scoped_to_authenticated_student_and_selected_period():
    conn = Connection()
    student = {
        "id": 42,
        "level": "2",
        "field_of_study": "Accounting",
        "status": "Day",
        "type": "HND",
    }

    report = get_student_attendance(conn, student, "2026-10-01", "2026-10-31")

    assert report["total"] == 1
    assert report["present_count"] == 1
    assert report["rows"][0]["subject_name"] == "Accounting"
    assert "a.student_id = %s" in conn.fake_cursor.queries[0]
    assert "cs.session_date BETWEEN %s AND %s" in conn.fake_cursor.queries[0]
    assert conn.fake_cursor.params[0] == [42, "2026-10-01", "2026-10-31", "2",
                                          "Accounting", "Day", "HND"]
