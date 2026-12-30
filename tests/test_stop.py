import fcntl
import signal
from unittest.mock import Mock

import pytest

from backend import stop


@pytest.fixture
def owner(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    library = tmp_path / "work/library"
    library.mkdir(parents=True)
    with (library / ".owner").open("w") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield file


def test_stop_local_backend(owner, monkeypatch):
    monkeypatch.setattr(stop, "pids", Mock(side_effect=[{42, 43}, {42, 44}]))
    monkeypatch.setattr(stop, "nous_running", lambda: True)
    kill = Mock(side_effect=lambda *_: owner.close())
    monkeypatch.setattr(stop.os, "kill", kill)
    stop.stop_backend()
    stop.stop_backend()
    kill.assert_called_once_with(42, signal.SIGTERM)


def test_unrelated_listener(owner, monkeypatch):
    monkeypatch.setattr(stop, "pids", Mock(side_effect=[{42}, {43}]))
    kill = Mock()
    monkeypatch.setattr(stop.os, "kill", kill)
    qdrant = Mock()
    monkeypatch.setattr(stop, "stop_qdrant", qdrant)
    with pytest.raises(SystemExit, match="Cannot confirm"):
        stop.main()
    kill.assert_not_called()
    qdrant.assert_not_called()


@pytest.mark.parametrize("ids,port", [("", ""), ("abc", "127.0.0.1:16443"), ("abc", "127.0.0.1:6333")])
def test_only_selected_qdrant(monkeypatch, ids, port):
    monkeypatch.setenv("NOUS_QDRANT_PORT", "16443")
    output = Mock(side_effect=[ids, port])
    monkeypatch.setattr(stop.subprocess, "check_output", output)
    run = Mock()
    monkeypatch.setattr(stop.subprocess, "run", run)
    if port.endswith(":6333"):
        with pytest.raises(SystemExit, match="Unexpected"):
            stop.stop_qdrant()
    else:
        stop.stop_qdrant()
    assert output.call_args_list[0].args[0] == ["docker", "compose", "-f", "compose.yaml", "ps", "-q", "qdrant"]
    if port.endswith(":16443"):
        run.assert_called_once_with(["docker", "stop", "abc"], check=True, stdout=stop.subprocess.DEVNULL)
    else:
        run.assert_not_called()
