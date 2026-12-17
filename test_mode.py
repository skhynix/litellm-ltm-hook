# Copyright 2026 litellm-ltm-hook contributors
# SPDX-License-Identifier: Apache-2.0

"""MEMMACHINE_MODE chooses the hook that memmachine_hook.memmachine_handler is.

Each case loads the hook in a fresh Python, the way LiteLLM does (by file path,
through litellm's own get_instance_fn), because the choice is made at import.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
PLATFORM = ROOT / "platform-hook" / "memmachine_hook.py"

LOAD = """
import sys
from litellm.proxy.types_utils.utils import get_instance_fn
handler = get_instance_fn("memmachine_hook.memmachine_handler", config_file_path=sys.argv[1])
print("FILE", type(handler).async_pre_call_hook.__code__.co_filename)
adapters = getattr(handler, "adapters", None)
if adapters is not None:
    core = sys.modules[type(adapters[0]).__module__].core
    print("ADAPTERS", len(adapters), core is sys.modules["memmachine_hook"], core.__file__)
"""


def load(tmp_path, **env):
    """Load the callback as LiteLLM would; (return code, stdout, stderr)."""
    clean = {k: v for k, v in os.environ.items()
             if not k.startswith("MEMMACHINE_") and k != "FORWARD_USER_INFO_HEADER_JWT_SECRET"}
    clean.update({"MEMMACHINE_BASE_URL": "http://memory.invalid", **env})
    # The config file is next to the hook, as in a deployment; cwd is elsewhere.
    done = subprocess.run([sys.executable, "-c", LOAD, str(ROOT / "config.yaml")],
                          cwd=tmp_path, env=clean, capture_output=True, text=True, timeout=120)
    return done.returncode, done.stdout, done.stderr


def source_file(out):
    return Path(next(line for line in out.splitlines() if line.startswith("FILE ")).split(" ", 1)[1])


@pytest.mark.parametrize("env", [{}, {"MEMMACHINE_MODE": "core"}, {"MEMMACHINE_MODE": " Core "},
                                 {"MEMMACHINE_MODE": ""}])
def test_core_is_the_default(tmp_path, env):
    code, out, err = load(tmp_path, **env)
    assert code == 0, err
    assert source_file(out) == ROOT / "memmachine_hook.py"
    assert "ADAPTERS" not in out


def test_a_gateway_key_alone_does_not_change_the_mode(tmp_path):
    """The mode is never guessed: this file's own MEMMACHINE_API_KEY may be any key."""
    code, out, err = load(tmp_path, MEMMACHINE_API_KEY="mmtg-looks-like-a-gateway-key")
    assert code == 0, err
    assert source_file(out) == ROOT / "memmachine_hook.py"


def test_platform_mode_loads_the_platform_hook(tmp_path):
    code, out, err = load(tmp_path, MEMMACHINE_MODE="platform", MEMMACHINE_API_KEY="mmtg-test",
                          MEMMACHINE_DEAD_LETTER=str(tmp_path / "dead-letter.jsonl"))
    assert code == 0, err
    assert source_file(out) == PLATFORM
    # Its adapters work on the platform hook's module, not on a second copy or on this file.
    adapters = next(line for line in out.splitlines() if line.startswith("ADAPTERS ")).split(" ", 3)
    assert int(adapters[1]) >= 2 and adapters[2] == "True" and Path(adapters[3]) == PLATFORM


def test_platform_mode_without_a_key_does_not_fall_back(tmp_path):
    code, out, err = load(tmp_path, MEMMACHINE_MODE="platform")
    assert code != 0
    assert "MEMMACHINE_API_KEY" in err


def test_an_unknown_mode_is_refused(tmp_path):
    code, out, err = load(tmp_path, MEMMACHINE_MODE="auto")
    assert code != 0
    assert "MEMMACHINE_MODE must be core or platform" in err
