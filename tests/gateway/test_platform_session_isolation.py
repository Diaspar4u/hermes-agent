"""Platform overrides share one routing, attribution and recovery contract."""
from dataclasses import replace

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig, load_gateway_config
from gateway.platforms.event import MessageEvent
from gateway.session import SessionStore, SessionSource, build_session_context, build_session_key, is_shared_multi_user_session


class TestPerPlatformSessionIsolation:
    @pytest.mark.parametrize("secondary_profile", ["doctor", "finance"])
    @pytest.mark.parametrize("secondary_per_user", [False, True])
    @pytest.mark.parametrize("platform_override", [False, True])
    def test_secondary_policy_drives_shared_store(
        self, tmp_path, monkeypatch, secondary_profile, secondary_per_user, platform_override,
    ):
        from pathlib import Path
        from gateway.run import GatewayRunner
        from plugins.platforms.telegram.adapter import TelegramAdapter

        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        home = tmp_path / ".hermes"
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        secondary_home = home / "profiles" / secondary_profile
        secondary_home.mkdir(parents=True)
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = GatewayConfig(
            multiplex_profiles=True,
            platforms={Platform.TELEGRAM: PlatformConfig(
                extra={"group_sessions_per_user": not secondary_per_user},
            )},
        )
        receiving_cfg = runner.config.platforms[Platform.TELEGRAM]
        runtime_cfg = PlatformConfig(extra={"group_sessions_per_user": secondary_per_user} if platform_override else {})
        runner._profile_configs = {secondary_profile: GatewayConfig(
            group_sessions_per_user=not secondary_per_user if platform_override else secondary_per_user,
            platforms={Platform.TELEGRAM: runtime_cfg},
        )}
        runner._init_session_store()
        store = runner.session_store
        store._profile_home_cache[secondary_profile] = secondary_home
        alice = SessionSource(platform=Platform.TELEGRAM, chat_id="group", chat_type="group",
                              user_id="alice", user_name="Alice", profile=secondary_profile)
        bob = replace(alice, user_id="bob", user_name="Bob")
        try:
            alice_entry = store.get_or_create_session(alice)
            bob_entry = store.get_or_create_session(bob)
            assert (alice_entry.session_id != bob_entry.session_id) is secondary_per_user
            assert alice_entry.session_key == (
                f"agent:{secondary_profile}:telegram:group:group"
                + (":alice" if secondary_per_user else "")
            )
            assert runner._session_key_for_source(alice) == alice_entry.session_key
            adapter = TelegramAdapter(receiving_cfg)
            adapter.set_session_store(store)
            assert adapter._source_session_key(alice) == alice_entry.session_key
            assert runner._prefix_inbound_sender_context(
                MessageEvent(text="hello", source=alice), alice, "hello"
            ) == ("hello" if secondary_per_user else "[Alice] hello")
            assert runner._prefix_inbound_sender_context(
                MessageEvent(text="hello", source=bob), bob, "hello"
            ) == ("hello" if secondary_per_user else "[Bob] hello")
        finally:
            store.close_all_db_handles()

    @staticmethod
    def _whatsapp_source(user_id, user_name):
        return SessionSource(
            platform=Platform.WHATSAPP,
            chat_id="120363000000000000@g.us",
            chat_type="group",
            user_id=user_id,
            user_name=user_name,
        )

    def test_override_drives_key_context_sender_and_authorization(
        self, tmp_path, monkeypatch
    ):
        from gateway.run import GatewayRunner

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        config = GatewayConfig(
            group_sessions_per_user=True,
            platforms={
                Platform.WHATSAPP: PlatformConfig(
                    enabled=True,
                    extra={"group_sessions_per_user": False},
                )
            },
        )
        store = SessionStore(sessions_dir=tmp_path, config=config)
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = config
        runner.session_store = store
        alice = self._whatsapp_source("alice@lid", "Alice")
        bob = self._whatsapp_source("bob@lid", "Bob")

        alice_entry = store.get_or_create_session(alice)
        bob_entry = store.get_or_create_session(bob)
        context = build_session_context(alice, config)

        assert alice_entry.session_key == bob_entry.session_key
        assert alice_entry.session_id == bob_entry.session_id
        assert runner._session_key_for_source(alice) == alice_entry.session_key
        bare_runner = GatewayRunner.__new__(GatewayRunner)
        bare_runner.config = config
        assert bare_runner._session_key_for_source(alice) == alice_entry.session_key
        assert context.shared_multi_user_session is True
        assert runner._prefix_inbound_sender_context(
            MessageEvent(text="hello", source=alice), alice, "hello"
        ) == "[Alice] hello"
        assert runner._same_origin_chat(alice, bob) is True
        assert runner._persisted_row_proves_owner(
            alice,
            {
                "source": "whatsapp",
                "user_id": "bob@lid",
                "chat_id": alice.chat_id,
                "thread_id": None,
            },
        ) is True

        config.platforms[Platform.WHATSAPP].extra["group_sessions_per_user"] = True
        assert store._generate_session_key(alice) != store._generate_session_key(bob)
        assert runner._same_origin_chat(alice, bob) is False
        assert runner._persisted_row_proves_owner(
            alice,
            {
                "source": "whatsapp",
                "user_id": "bob@lid",
                "chat_id": alice.chat_id,
                "thread_id": None,
            },
        ) is False
        store.close_all_db_handles()

    @pytest.mark.parametrize("thread_per_user", [False, True])
    def test_prospective_discord_thread_persists_one_identity(
        self, tmp_path, monkeypatch, thread_per_user
    ):
        from gateway.run import GatewayRunner

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        config = GatewayConfig(
            group_sessions_per_user=True,
            thread_sessions_per_user=not thread_per_user,
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    extra={"thread_sessions_per_user": thread_per_user},
                )
            },
        )
        store = SessionStore(sessions_dir=tmp_path, config=config)
        discord = SessionSource(
            platform=Platform.DISCORD,
            chat_id="channel-1",
            chat_type="group",
            user_id="alice",
            user_name="Alice",
            prospective_thread_id="future-thread",
        )
        telegram = replace(discord, platform=Platform.TELEGRAM, prospective_thread_id=None)
        discord_dm = replace(discord, chat_type="dm", chat_id="dm-1")

        entry = store.get_or_create_session(discord)
        persistence = store._persistence_for_key(entry.session_key)
        row = persistence.sessions.get(entry.session_id)
        assert row is not None

        expected_key = "agent:main:discord:thread:channel-1:future-thread"
        assert entry.session_key == expected_key + (":alice" if thread_per_user else "")
        follow_up = replace(
            discord, chat_type="thread", thread_id="future-thread",
            prospective_thread_id=None, user_id="bob", user_name="Bob",
        )
        follow_up_entry = store.get_or_create_session(follow_up)
        assert (entry.session_key != follow_up_entry.session_key) is thread_per_user
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config, runner.session_store = config, store
        assert runner._same_origin_chat(discord, follow_up) is not thread_per_user
        assert build_session_context(discord, config).shared_multi_user_session is not thread_per_user
        for source in (discord, follow_up):
            assert runner._prefix_inbound_sender_context(
                MessageEvent(text="hello", source=source), source, "hello"
            ) == ("hello" if thread_per_user else f"[{source.user_name}] hello")
        assert row.chat_type == "thread"
        assert row.thread_id == "future-thread"
        assert build_session_key(telegram) == "agent:main:telegram:group:channel-1:alice"
        assert is_shared_multi_user_session(telegram) is False
        assert "future-thread" not in build_session_key(discord_dm)
        store.close_all_db_handles()

    def test_group_sharing_keeps_thread_senders_attributed(self, tmp_path, monkeypatch):
        from gateway.run import GatewayRunner

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        config = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(extra={
            "group_sessions_per_user": False, "thread_sessions_per_user": True,
        })})
        store = SessionStore(sessions_dir=tmp_path, config=config)
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config, runner.session_store = config, store
        alice = SessionSource(
            platform=Platform.DISCORD, chat_id="channel", chat_type="thread",
            thread_id="thread", user_id="alice", user_name="Alice",
        )
        bob = replace(alice, user_id="bob", user_name="Bob")
        try:
            alice_entry = store.get_or_create_session(alice)
            bob_entry = store.get_or_create_session(bob)
            assert alice_entry.session_key == bob_entry.session_key == (
                "agent:main:discord:thread:channel:thread"
            )
            assert alice_entry.session_id == bob_entry.session_id
            for source in (alice, bob):
                assert runner._prefix_inbound_sender_context(
                    MessageEvent(text="hello", source=source), source, "hello"
                ) == f"[{source.user_name}] hello"
        finally:
            store.close_all_db_handles()

    def test_durable_profile_owner_controls_shared_key_recovery(
        self, tmp_path, monkeypatch
    ):

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setattr(
            "hermes_cli.profiles.get_active_profile_name", lambda: "default"
        )
        source = self._whatsapp_source("member@lid", "Member")
        isolated = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
        legacy = isolated.get_or_create_session(source)
        isolated_db = isolated._persistence_for_key(legacy.session_key)
        assert isolated_db.sessions.get(legacy.session_id).profile_name == "default"
        isolated.append_to_transcript(
            legacy.session_id,
            {"role": "user", "content": "legacy group context"},
        )
        isolated.close_all_db_handles()
        # A fresh route namespace exercises durable peer recovery without the old hot route.
        routing_dir = tmp_path / "fresh-routing"
        routing_dir.mkdir()

        shared = SessionStore(
            sessions_dir=routing_dir,
            config=GatewayConfig(
                platforms={
                    Platform.WHATSAPP: PlatformConfig(
                        enabled=True,
                        extra={"group_sessions_per_user": False},
                    )
                }
            ),
        )
        recovered = shared.get_or_create_session(source)
        shared_db = shared._persistence_for_key(recovered.session_key)
        assert shared_db is not None

        assert recovered.session_id == legacy.session_id
        assert recovered.session_key == (
            "agent:main:whatsapp:group:120363000000000000@g.us"
        )
        assert shared_db.sessions.get(recovered.session_id).profile_name == "default"
        assert [row.content for row in shared_db.messages.read_transcript(recovered.session_id)] == [
            "legacy group context",
        ]

        bare = object.__new__(SessionStore)
        bare.config = GatewayConfig()
        assert not bare._recovered_row_allowed_for_active_profile(
            requested_session_key=recovered.session_key,
            recovered={
                "session_key": recovered.session_key,
                "profile_name": "doctor",
            },
        )
        bare.config = GatewayConfig(multiplex_profiles=True)
        for durable_profile, allowed in (("doctor", True), ("finance", False)):
            assert bare._recovered_row_allowed_for_active_profile(
                requested_session_key="agent:doctor:whatsapp:group:family",
                recovered={
                    "session_key": "agent:main:whatsapp:group:family:member",
                    "profile_name": durable_profile,
                },
            ) is allowed
        shared.close_all_db_handles()


class TestPlatformExtraLoading:
    @pytest.mark.parametrize("with_bridged_key", [False, True])
    def test_top_level_platform_nested_extra_survives_loading(
        self, tmp_path, monkeypatch, with_bridged_key
    ):
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        policy = "  group_policy: open\n" if with_bridged_key else ""
        (hermes_home / "config.yaml").write_text(
            "whatsapp:\n"
            "  extra:\n"
            "    group_sessions_per_user: false\n"
            "    bridge_port: 3000\n"
            "    group_policy: allowlist\n"
            f"{policy}",
            encoding="utf-8",
        )
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        extra = load_gateway_config().platforms[Platform.WHATSAPP].extra

        assert extra["group_sessions_per_user"] is False
        assert extra["bridge_port"] == 3000
        if with_bridged_key:
            assert extra["group_policy"] == "open"
