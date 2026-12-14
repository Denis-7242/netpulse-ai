from streamlit.testing.v1 import AppTest


def test_dashboard_runs_on_synthetic():
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 6 and len(at.metric) >= 5
