"""TCP message protocol between orchestrator and LLM server, and the shared interaction log.

Messages are UTF-8 text sent in 1024-byte chunks and terminated by <END>.
The client ends a session by sending "exit".
"""

import socket
import time

try:
    import fcntl
except ImportError:  # Windows: no advisory locks, single writer assumed
    fcntl = None

END = b"<END>"
CHUNK = 1024
EXIT = "exit"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 65432


def send_message(conn, text):
    data = text.encode("utf-8") + END
    for i in range(0, len(data), CHUNK):
        conn.sendall(data[i : i + CHUNK])


def receive_message(conn):
    """Return the next message, or None if the peer closed the connection."""
    buffer = b""
    while not buffer.endswith(END):
        chunk = conn.recv(CHUNK)
        if not chunk:
            return None
        buffer += chunk
    return buffer.removesuffix(END).decode("utf-8")


def append_log(path, text):
    """Append to the interaction log; server and client may write to the same file."""
    if not path:
        return
    with open(path, "a", encoding="utf-8") as f:
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(text + "\n")
        finally:
            if fcntl:
                fcntl.flock(f, fcntl.LOCK_UN)


def wait_for_server(host, port, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.5)
    return False


class LLMClient:
    """Callable client: send one prompt, return the server's answer."""

    def __init__(self, host=DEFAULT_HOST, port=DEFAULT_PORT):
        self.sock = socket.create_connection((host, port))

    def __call__(self, prompt):
        send_message(self.sock, prompt)
        answer = receive_message(self.sock)
        if answer is None:
            raise ConnectionError("LLM server closed the connection")
        return answer

    def close(self):
        try:
            send_message(self.sock, EXIT)
            receive_message(self.sock)
        finally:
            self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
