"""Default-pool DB work must remain inside the shutdown close boundary."""

import asyncio
import json
import logging
import threading
import time
from typing import cast

import pytest

import gateway.run as gw_mod
from gateway import status
from tests.gateway.test_shutdown_executor_quiesce import _FakeGateway


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_caller", [False, True])
async def test_untracked_default_worker_blocks_session_db_close(monkeypatch, cancel_caller):
    events = []
    gateway = cast(gw_mod.GatewayRunner, _FakeGateway(events))
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def write_after_release():
        started.set()
        try:
            assert release.wait(10.0)
            events.append("default_worker_write")
        finally:
            finished.set()

    future = asyncio.get_running_loop().run_in_executor(None, write_after_release)
    assert started.wait(2.0)
    if cancel_caller:
        future.cancel()
    monkeypatch.setattr(gw_mod, "_EXECUTOR_QUIESCE_TIMEOUT", 0.0)
    try:
        await gw_mod.GatewayRunner.stop(gateway)
        assert "close:session_db" not in events, events
    finally:
        release.set()
        assert finished.wait(2.0)
        if not cancel_caller:
            await future


@pytest.mark.asyncio
async def test_completed_default_worker_allows_session_db_close():
    events = []
    gateway = cast(gw_mod.GatewayRunner, _FakeGateway(events))
    await asyncio.get_running_loop().run_in_executor(None, events.append, "default_worker_write")
    await gw_mod.GatewayRunner.stop(gateway)
    assert "close:session_db" in events, events
    assert events.index("default_worker_write") < events.index("close:session_db")


@pytest.mark.asyncio
async def test_terminal_status_flush_survives_executor_close(monkeypatch, tmp_path, caplog):
    status_path = tmp_path / "gateway_state.json"
    entered = threading.Event()
    release = threading.Event()
    flush_entered = threading.Event()

    def write_when_released(path, payload):
        entered.set()
        assert release.wait(10.0)
        status._write_json_file(path, payload)

    writer = status._RuntimeStatusWriter(write_when_released)
    original_flush = writer.flush

    def release_then_flush(timeout=2.0):
        flush_entered.set()
        release.set()
        return original_flush(timeout=timeout)

    monkeypatch.setattr(writer, "flush", release_then_flush)
    monkeypatch.setattr(status, "_runtime_status_writer", writer)
    monkeypatch.setattr(gw_mod, "_hermes_home", tmp_path)
    monkeypatch.setattr(gw_mod, "_shutdown_gateway_health_export", lambda runner: None)
    monkeypatch.setattr(gw_mod, "_EXECUTOR_QUIESCE_TIMEOUT", 0.0)
    gateway = cast(gw_mod.GatewayRunner, _FakeGateway([]))
    gateway._update_runtime_status = lambda state, reason: writer.submit(status_path, {"gateway_state": state})
    ctx = gw_mod.GatewayShutdownMixin._StopContext(deferred_count=lambda: 0, started_at=time.monotonic())
    caplog.set_level(logging.DEBUG, logger="gateway.run")
    await asyncio.get_running_loop().run_in_executor(None, lambda: None)
    try:
        gw_mod.GatewayRunner._stop_quiesce_and_close_session_dbs(gateway, 2.0, ctx)
        await gw_mod.GatewayRunner._stop_persist_exit_state(gateway, ctx)
        assert entered.wait(2.0)
        assert flush_entered.is_set(), {
            "submitted_generation": writer._submitted_generation,
            "write_started": entered.is_set(),
            "persisted_before_return": status_path.exists(),
        }
        assert json.loads(status_path.read_text())["gateway_state"] == "stopped"
    finally:
        release.set()
        assert original_flush(timeout=2.0)
        assert json.loads(status_path.read_text())["gateway_state"] == "stopped"
