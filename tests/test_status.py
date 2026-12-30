import select
import signal
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from backend import status


@pytest.fixture
def launcher_link(tmp_path):
    checkout = tmp_path / "Project Nous"
    checkout.mkdir()
    launcher = checkout / "nous"
    launcher.write_bytes((Path(__file__).parents[1] / "nous").read_bytes())
    launcher.chmod(0o755)
    link = tmp_path / "nous"
    link.symlink_to(launcher)
    return link


@pytest.mark.parametrize("command", ["start", "stop"])
def test_command_from_another_directory(tmp_path, command, launcher_link):
    link = launcher_link
    checkout = link.resolve().parent
    action = checkout / command
    action.write_text('#!/bin/sh\npwd\n')
    action.chmod(0o755)
    assert subprocess.check_output([link, command], cwd=tmp_path, text=True).strip() == str(checkout.resolve())
    assert subprocess.run([link, command, "extra"], cwd=tmp_path).returncode == 2


@pytest.mark.parametrize("stop_code,start_code", [(0, 0), (7, 0), (0, 8)])
def test_restart(tmp_path, launcher_link, stop_code, start_code):
    checkout = launcher_link.resolve().parent
    for name, code in [("stop", stop_code), ("start", start_code)]:
        script = checkout / name
        script.write_text(f'#!/bin/sh\necho {name} "$@"\nexit {code}\n')
        script.chmod(0o755)
    result = subprocess.run([launcher_link, "restart"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == (stop_code or start_code)
    assert result.stdout.splitlines() == (["stop"] if stop_code else ["stop", "start --background"])


def test_live_logs(tmp_path, launcher_link):
    command = [launcher_link, "logs"]
    missing = subprocess.run(command, cwd=tmp_path, capture_output=True, timeout=5)
    assert missing.returncode == 1 and b"nous start" in missing.stderr
    log = launcher_link.resolve().parent / "work/nous.log"
    log.parent.mkdir()
    log.write_text("old\n" + "recent\n" * 50)
    viewer = subprocess.Popen(command, cwd=tmp_path, stdout=subprocess.PIPE, start_new_session=True)

    def expect_output(expected):
        output = b""
        while len(output) < len(expected):
            assert select.select([viewer.stdout], [], [], 5)[0]
            chunk = viewer.stdout.read1(4096)
            assert chunk
            output += chunk
        assert output == expected

    try:
        expect_output(b"recent\n" * 50)
        with log.open("a") as stream:
            stream.write("live\n")
        expect_output(b"live\n")
        viewer.send_signal(signal.SIGINT)
        viewer.wait(timeout=5)
    finally:
        if viewer.poll() is None:
            viewer.kill()
            viewer.wait()


def test_docker_offline(monkeypatch, capsys):
    monkeypatch.setattr(status, "nous_running", lambda: False)
    monkeypatch.setattr(status, "docker_ready", lambda: False)
    monkeypatch.setattr(status, "qdrant_status", Mock(side_effect=AssertionError))
    status.main()
    output = capsys.readouterr().out
    assert "stopped" in output and "Docker unavailable" in output


@pytest.mark.parametrize("code,expected", [(200, "ready at 127.0.0.1:16443"), (503, "running but not ready")])
def test_qdrant_readiness(monkeypatch, code, expected):
    monkeypatch.setenv("NOUS_QDRANT_PORT", "16443")
    output = Mock(side_effect=["abc", "127.0.0.1:16443"])
    monkeypatch.setattr(status.subprocess, "check_output", output)
    connection = Mock()
    connection.getresponse.return_value.status = code
    monkeypatch.setattr(status, "HTTPConnection", Mock(return_value=connection))
    assert status.qdrant_status() == expected
    connection.request.assert_called_once_with("GET", "/readyz")
    assert [c.args[0][4] for c in output.call_args_list] == ["ps", "port"]
