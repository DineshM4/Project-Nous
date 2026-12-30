from unittest.mock import Mock, call

import pytest

from backend import start


@pytest.fixture
def launch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(start, "start_qdrant", Mock())
    monkeypatch.setattr(start, "nous_running", Mock(return_value=False))
    server = Mock()
    monkeypatch.setattr(start.uvicorn, "run", server)
    return server


def test_simultaneous_launch_and_restart(launch):
    # Simulate a second command before the first server opens its socket.
    launch.side_effect = lambda *args, **kwargs: start.main()
    start.main()
    launch.assert_called_once_with("backend.app:app", host="127.0.0.1", port=8000)
    start.start_qdrant.assert_called_once()
    launch.side_effect = None
    start.main()
    assert launch.call_count == 2


def test_existing_server_restores_qdrant(launch):
    start.nous_running.return_value = True
    start.main()
    start.start_qdrant.assert_called_once()
    launch.assert_not_called()


def test_library_in_use(launch, tmp_path):
    library = tmp_path / "work/library"
    library.mkdir(parents=True)
    with (library / ".owner").open("w") as owner:
        assert not start.locked(owner)
        with pytest.raises(SystemExit, match="library is busy"):
            start.main()
    launch.assert_not_called()


def test_other_service(monkeypatch):
    connection = Mock()
    connection.getresponse.return_value.status = 404
    monkeypatch.setattr(start, "HTTPConnection", Mock(return_value=connection))
    with pytest.raises(SystemExit, match="Port 8000 is busy"):
        start.nous_running()


def test_macos_docker_start_and_readiness(monkeypatch):
    monkeypatch.setattr(start.sys, "platform", "darwin")
    monkeypatch.setattr(start, "docker_ready", Mock(side_effect=[False, True]))
    monkeypatch.setenv("NOUS_QDRANT_PORT", "16443")
    run = Mock()
    monkeypatch.setattr(start.subprocess, "run", run)
    monkeypatch.setattr(start.subprocess, "check_output", Mock(return_value="127.0.0.1:16443\n"))
    start.start_qdrant()
    assert run.call_args_list[:2] == [
        call(["open", "-a", "Docker"], check=True),
        call(["docker", "compose", "up", "-d", "qdrant"], check=True),
    ]
    assert run.call_args.args[0][-1] == "http://127.0.0.1:16443/readyz"
    assert run.call_args.kwargs["check"]


def test_background_launch(launch, monkeypatch, capsys):
    process = Mock()
    process.pid = 123
    process.poll.return_value = None
    spawn = Mock(return_value=process)
    monkeypatch.setattr(start.subprocess, "Popen", spawn)
    start.nous_running.side_effect = [False, True]
    start.main(background=True)
    launch.assert_not_called()
    args = spawn.call_args.kwargs
    assert args["start_new_session"] and args["pass_fds"]
    assert args["stdin"] == start.subprocess.DEVNULL
    assert args["stderr"] == start.subprocess.STDOUT
    assert args["stdout"].name.endswith("work/nous.log")
    assert "PID 123" in capsys.readouterr().out


def test_background_failure(launch, monkeypatch):
    process = Mock(returncode=1)
    process.poll.return_value = 1
    monkeypatch.setattr(start.subprocess, "Popen", Mock(return_value=process))
    with pytest.raises(SystemExit, match="exited during startup.*nous.log"):
        start.main(background=True)


def test_launcher_reads_only_gemini_key_and_respects_explicit_override(launch, tmp_path, monkeypatch):
    pytest.importorskip("dotenv")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.delenv("OTHER_SETTING", raising=False)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=fake-test-key\nOTHER_SETTING=ignored\n")
    start.main()
    assert start.os.environ["GEMINI_API_KEY"] == ""
    monkeypatch.delenv("GEMINI_API_KEY")
    start.main()
    assert start.os.environ["GEMINI_API_KEY"] == "fake-test-key"
    assert "OTHER_SETTING" not in start.os.environ
