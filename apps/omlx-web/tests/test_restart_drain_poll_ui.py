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


def test_lost_202_still_gets_the_worst_case_budget():
    """#202: when the 202 is lost mid-restart the UI has no body to read;
    it must still budget the worst case (drain 180 + startup 60 + respawn
    15 + margin 60) rather than the old fixed 60 s."""
    script = DASHBOARD_JS.read_text()
    start = script.index("async restartServerStart()")
    catch_start = script.index("} catch (err) {", start)
    catch_end = script.index("if (response.status === 503)", catch_start)
    catch_branch = script[catch_start:catch_end]
    assert "this._restartServerPoll((180 + 60 + 15 + 60) * 1000);" in catch_branch
