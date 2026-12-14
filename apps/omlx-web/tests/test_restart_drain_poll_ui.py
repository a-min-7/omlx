from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_JS = ROOT / "omlx_web/static/js/dashboard.js"


def test_restart_poll_deadline_is_budgeted_from_the_202_body():
    """#202: the server drains before it restarts; a fixed 60 s poll would
    declare a timeout on a legitimate restart. The poll budget comes from
    drain.grace_seconds and last_startup_seconds, with the server's
    RESTART_STARTUP_FALLBACK_S (60) and respawn allowance (15) as constants."""
    script = DASHBOARD_JS.read_text()
    start = script.index("if (response.status !== 202)")
    end = script.index("_restartServerPoll(maxWaitMs", start)
    body = script[start:end]

    assert "data.drain.grace_seconds" in body
    assert "data.last_startup_seconds" in body
    # the conservative fallback for a null last_startup_seconds
    assert "let startupSeconds = 60;" in body
    assert "const respawnAllowanceSeconds = 15;" in body
    assert "drainGraceSeconds + startupSeconds + respawnAllowanceSeconds" in body


def test_restart_poll_accepts_a_budget_with_a_60s_default():
    script = DASHBOARD_JS.read_text()
    assert "_restartServerPoll(maxWaitMs = 60000)" in script
    assert "const deadline = Date.now() + maxWaitMs;" in script
    assert "const deadline = Date.now() + 60000;" not in script
