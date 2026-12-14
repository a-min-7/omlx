# SPDX-License-Identifier: Apache-2.0
"""#87: a setting the running server only reads at start must say so.

`POST /admin/api/global-settings` returns `runtime_applied` and nothing else,
so flipping a restart-only key (measured: `distributed_inference_enabled`)
answered "Settings saved successfully." while the feature stayed dark until a
restart. The response now names the complement.
"""

import ast
import asyncio
import socket
import textwrap
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import omlx
from omlx.admin import routes as admin_routes
from omlx.admin.routes import GlobalSettingsRequest, update_global_settings

# The contract, written out rather than read from the code: a test that
# mirrors the constant cannot say what the constant should be.
EXPECTED_RESTART_ONLY = (
    "distributed_inference_enabled",
    "host",
    "initial_cache_blocks",
    "mcp_config",
    "port",
    "tls_cert_file",
    "tls_enabled",
    "tls_key_file",
    "tls_port",
)

ROUTES_PATH = Path(admin_routes.__file__)

def _loads(function_source: str, read: str) -> bool:
    """Whether the function reads that dotted attribute rather than writing it.

    The distinction matters and is why this is not a substring test: the first
    version of the set cited ``_apply_env_overrides`` for
    ``initial_cache_blocks``, where the attribute appears only as an
    assignment target fed from ``os.getenv``. A substring check passes there.
    """
    tree = ast.parse(textwrap.dedent(function_source))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or not isinstance(node.ctx, ast.Load):
            continue
        path = ast.unparse(node)
        if path == read or path.endswith("." + read):
            return True
    return False



def _global_settings(host: str = "127.0.0.1"):
    gs = MagicMock()
    gs.server.host = host
    gs.server.port = 8000
    gs.server.log_level = "info"
    gs.server.server_aliases = []
    gs.server.preserve_mid_system_cache = True
    gs.auth.api_key = None
    gs.auth.skip_api_key_verification = False
    gs.validate.return_value = []
    gs.save.return_value = None
    return gs


@contextmanager
def _patched(gs):
    original = admin_routes._get_global_settings
    admin_routes._get_global_settings = lambda: gs
    lookup = socket.getfqdn
    socket.getfqdn = lambda: "mac.example"
    try:
        yield
    finally:
        admin_routes._get_global_settings = original
        socket.getfqdn = lookup


def _save(**fields):
    gs = _global_settings()
    with _patched(gs):
        result = asyncio.run(
            update_global_settings(
                request=GlobalSettingsRequest(**fields), is_admin=True
            )
        )
    return result, gs


class TestTheIssueReproduction:
    def test_a_restart_only_change_is_named_in_the_message(self):
        result, gs = _save(distributed_inference_enabled=True)
        assert result["restart_required"] == ["distributed_inference_enabled"]
        assert "Restart required for: distributed_inference_enabled." in result["message"]
        assert "distributed_inference_enabled" not in result["runtime_applied"]
        # It is still persisted: the restart is what applies it, not a refusal.
        assert gs.server.distributed_inference_enabled is True

    def test_a_setting_that_applies_now_keeps_the_plain_message(self):
        result, _ = _save(sampling_temperature=0.3)
        assert result["restart_required"] == []
        assert result["message"] == "Settings saved successfully."

    def test_only_the_restart_keys_of_a_mixed_save_are_named(self):
        result, _ = _save(host="127.0.0.1", sampling_temperature=0.3)
        assert result["restart_required"] == ["host"]
        assert "sampling_temperature" not in result["message"]


@pytest.mark.parametrize("key", EXPECTED_RESTART_ONLY)
def test_every_restart_only_key_is_reported_when_sent(key):
    value = {
        "host": "127.0.0.1",
        "port": 8000,
        "tls_enabled": False,
        "tls_port": 8443,
        "tls_cert_file": "",
        "tls_key_file": "",
        "distributed_inference_enabled": False,
        "mcp_config": "",
        "initial_cache_blocks": 8,
    }[key]
    result, _ = _save(**{key: value})
    assert result["restart_required"] == [key]


# The attribute each witness function must actually read, so a witness cannot
# name a real function that reads something else (t4's F1: the first version
# cited init_server's auth check for the bind address).
_WITNESS_READS = {
    "host": "server.host",
    "port": "server.port",
    "tls_enabled": "tls.enabled",
    "tls_port": "tls.port",
    "tls_cert_file": "tls.cert_file",
    "tls_key_file": "tls.key_file",
    "distributed_inference_enabled": "distributed_inference_enabled",
    "mcp_config": "mcp.config_path",
    "initial_cache_blocks": "initial_cache_blocks",
}


class TestTheSetStaysHonest:
    def test_the_set_is_exactly_the_contract(self):
        assert set(admin_routes._RESTART_ONLY_SETTINGS) == set(EXPECTED_RESTART_ONLY)

    def test_each_witness_points_at_a_reader(self):
        # A witness names "file.py:function"; this finds that function in that
        # file and asserts its body reads the setting. A line number could rot
        # into a plausible but different mechanism; a symbol plus the read it
        # must contain cannot pass while pointing somewhere else.
        package = Path(omlx.__file__).parent
        assert set(_WITNESS_READS) == set(EXPECTED_RESTART_ONLY)
        for key, witness in admin_routes._RESTART_ONLY_SETTINGS.items():
            file_name, _, function = witness.partition(":")
            assert function, f"{key} has no function in its witness: {witness!r}"
            source = (package / file_name).read_text()
            tree = ast.parse(source)
            bodies = [
                ast.get_source_segment(source, node)
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == function
            ]
            assert bodies, f"{key}: {file_name} defines no {function}()"
            assert any(
                _loads(body_source, _WITNESS_READS[key]) for body_source in bodies
            ), (
                f"{key}: {function}() in {file_name} does not READ "
                f"{_WITNESS_READS[key]} (a write, or an env override, does not "
                "make it restart-only)"
            )


    def test_every_entry_is_a_real_request_field(self):
        tree = ast.parse(ROUTES_PATH.read_text())
        request = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name == "GlobalSettingsRequest"
        )
        fields = {
            statement.target.id
            for statement in request.body
            if isinstance(statement, ast.AnnAssign)
        }
        assert set(admin_routes._RESTART_ONLY_SETTINGS) <= fields

    def test_no_request_field_is_left_unhandled(self):
        # The class pin: a field added to the request model must either be a
        # declared restart-only setting or be touched by the route body. A new
        # field that is neither is silently dropped today, and that is the
        # defect this issue is a single instance of.
        source = ROUTES_PATH.read_text()
        tree = ast.parse(source)
        request = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name == "GlobalSettingsRequest"
        )
        fields = [
            statement.target.id
            for statement in request.body
            if isinstance(statement, ast.AnnAssign)
        ]
        route = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "update_global_settings"
        )
        body = ast.get_source_segment(source, route)
        unhandled = [
            name
            for name in fields
            if name not in admin_routes._RESTART_ONLY_SETTINGS
            and f"request.{name}" not in body
            and f'"{name}" in request.model_fields_set' not in body
        ]
        assert unhandled == []
