"""Active profile resolution and retained downstream profile-state guard."""
from __future__ import annotations

from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Helpers — set up a fake Hermes root with two profiles, monkeypatch the
# resolver helpers so the classifier sees the test layout.
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_hermes(tmp_path, monkeypatch):
    """Build a fake Hermes layout:

        <tmp>/
          skills/foo/SKILL.md           # default profile
          plugins/foo/__init__.py
          cron/<state>
          memories/MEMORY.md
          profiles/
            hermes-security/
              skills/foo/SKILL.md       # named profile
              plugins/...
            coder/
              skills/foo/SKILL.md       # another named profile
    """
    root = tmp_path / "fake-hermes"
    (root / "skills" / "foo").mkdir(parents=True)
    (root / "skills" / "foo" / "SKILL.md").write_text("# default skill\n")
    (root / "plugins" / "foo").mkdir(parents=True)
    (root / "memories").mkdir(parents=True)
    (root / "cron").mkdir(parents=True)

    sec_home = root / "profiles" / "hermes-security"
    (sec_home / "skills" / "foo").mkdir(parents=True)
    (sec_home / "skills" / "foo" / "SKILL.md").write_text("# sec skill\n")
    (sec_home / "plugins").mkdir(parents=True)

    coder_home = root / "profiles" / "coder"
    (coder_home / "skills" / "foo").mkdir(parents=True)
    (coder_home / "skills" / "foo" / "SKILL.md").write_text("# coder skill\n")

    # Monkeypatch the resolver functions used by file_safety so each test
    # can choose which profile is "active".
    import hermes_constants
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: root)

    import agent.file_safety as fs
    monkeypatch.setattr(fs, "_hermes_root_path", lambda: root)

    return {
        "root": root,
        "default_home": root,
        "security_home": sec_home,
        "coder_home": coder_home,
    }


def _set_active_home(monkeypatch, hermes_home: Path):
    """Point file_safety._hermes_home_path at a specific profile dir."""
    import agent.file_safety as fs
    monkeypatch.setattr(fs, "_hermes_home_path", lambda: hermes_home)


# ---------------------------------------------------------------------------
# _resolve_active_profile_name
# ---------------------------------------------------------------------------


class TestResolveActiveProfileName:
    def test_default_when_home_is_root(self, fake_hermes, monkeypatch):
        _set_active_home(monkeypatch, fake_hermes["default_home"])
        from agent.file_safety import _resolve_active_profile_name
        assert _resolve_active_profile_name() == "default"


    def test_falls_back_to_default_on_resolution_failure(self, fake_hermes, monkeypatch):
        """If HERMES_HOME resolution raises, return 'default' rather than crashing the tool."""
        import agent.file_safety as fs

        def _boom():
            raise RuntimeError("simulated")

        monkeypatch.setattr(fs, "_hermes_home_path", _boom)
        # Should not raise — falls back to "default"
        assert fs._resolve_active_profile_name() == "default"


@pytest.mark.parametrize("area", ["skills", "plugins", "cron", "memories"])
def test_scoped_targets_follow_resolved_profile_ownership(fake_hermes, monkeypatch, area):
    from agent.file_safety import classify_cross_profile_target
    _set_active_home(monkeypatch, fake_hermes["security_home"])
    root = fake_hermes["root"]
    default = classify_cross_profile_target(str(root / area / "entry"))
    other = classify_cross_profile_target(str(fake_hermes["coder_home"] / area / "entry"))
    assert default is not None and default["target_profile"] == "default"
    assert other is not None and other["target_profile"] == "coder"
    assert classify_cross_profile_target(str(fake_hermes["security_home"] / area / "entry")) is None
    assert classify_cross_profile_target(str(root / "config.yaml")) is None


@pytest.mark.platforms("posix")
def test_symlink_cannot_disguise_other_profile(fake_hermes, monkeypatch, tmp_path):
    from agent.file_safety import classify_cross_profile_target
    _set_active_home(monkeypatch, fake_hermes["security_home"])
    alias = tmp_path / "alias"
    alias.symlink_to(fake_hermes["coder_home"] / "skills", target_is_directory=True)
    result = classify_cross_profile_target(str(alias / "foo" / "SKILL.md"))
    assert result is not None and result["target_profile"] == "coder"
