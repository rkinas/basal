"""SIGTERM that runs the exit handlers and still ends the process as a SIGTERM: for the entry point of a command. And
what must not outlive a process that ends without them (os._exit: a stalled engine's --stall-exit): hard_exit."""
import atexit
import os
import signal
import sys
import threading

_ending = False  # (SIGTERM: the exit handlers are running)
_before_hard_exit = []  # callables run before the process ends without its exit handlers (on_hard_exit)


def on_hard_exit(fn):
    """fn() runs before the process ends without its exit handlers (hard_exit, a second SIGTERM): a child's process
    group killed, a temporary directory removed. It must not wait on anything that may hang (a stalled engine)."""
    _before_hard_exit.append(fn)


def run_hard_exit_hooks():
    """The on_hard_exit callables, the newest first, each once; an error in one does not stop the others."""
    while _before_hard_exit:
        fn = _before_hard_exit.pop()
        try:
            fn()
        except BaseException:  # noqa: BLE001  (the process is ending: the others still get their turn)
            pass


def hard_exit(status):
    """os._exit(status), the on_hard_exit callables first and the output flushed: for a process whose threads cannot
    be waited for (a stuck engine thread), which atexit would wait on. Without it the vLLM chat server, whose GPU
    memory a restarted server needs, and its engine processes outlived a --stall-exit."""
    run_hard_exit_hooks()
    for f in (sys.stdout, sys.stderr):
        try:
            f.flush()
        except (OSError, ValueError, AttributeError):
            pass
    os._exit(status)


def _pid_taken(pid):
    """Whether a process has this pid now."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # (another user's process)
        return True
    return True


def end_group(proc, hard=False):
    """SIGTERM (hard: SIGKILL) to the process group of a child started in a session of its own (start_new_session):
    the child and whatever it started (vLLM's engine and GPU workers). Without process groups (Windows), to the child
    alone. A child this process already reaped: its group only while no process has its pid (a process group id is not
    given to another group while any of its processes lives, but a free pid is reused, and its new owner may lead a
    group of its own)."""
    try:
        if hasattr(os, "killpg"):
            if proc.returncode is not None and _pid_taken(proc.pid):
                return
            os.killpg(proc.pid, signal.SIGKILL if hard else signal.SIGTERM)
        elif proc.poll() is None:
            proc.kill() if hard else proc.terminate()
    except (ProcessLookupError, PermissionError):
        pass


def _terminate(signum, frame):
    """The exit handlers (a child process started with atexit.register(close), a temporary directory removed by atexit)
    get their turn; then the default action returns and the signal is sent again, so the process ends the way an
    unhandled SIGTERM ends it: status -15 for its parent, which is what systemd, docker and a shell wait for. A second
    SIGTERM while they run (a child's close waits for it to stop) ends the process at once, after the on_hard_exit
    callables (the children killed): before, it ran every exit handler again inside the first."""
    global _ending
    if _ending:
        run_hard_exit_hooks()
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)
        return
    _ending = True
    try:
        atexit._run_exitfuncs()
    finally:
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)


def exit_on_sigterm():
    """Python's default SIGTERM ends the process at once: no atexit handler runs, so a child process started with
    atexit.register(close) or a temporary directory removed by atexit outlives a `kill` / `docker stop` / `systemctl
    stop`. Called from the entry point of a command (basal-serve), never from a function of the library: a program
    that uses basal as a library keeps its own signal handling. A handler somebody installed already stays; only the
    main thread can install one."""
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGTERM"):
        return
    if signal.getsignal(signal.SIGTERM) is signal.SIG_DFL:
        signal.signal(signal.SIGTERM, _terminate)
    # SIGHUP (the terminal closed, a supervisor's reload) ended the process at once, without the exit handlers: the
    # vLLM servers of --think and --chat outlived it. It now ends it as SIGTERM does (uvicorn's graceful shutdown
    # while serving, then the exit handlers). Under nohup (SIGHUP ignored) it stays ignored.
    if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP) is signal.SIG_DFL:
        signal.signal(signal.SIGHUP, _hangup)


def _hangup(signum, frame):
    """SIGHUP: SIGTERM to this process, which uvicorn takes while serving (and _terminate otherwise)."""
    os.kill(os.getpid(), signal.SIGTERM)
