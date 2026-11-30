#!/usr/bin/env python3
"""Report an Assist voice state to the Xiaozhi speaker lamp endpoint.

Usage: led-state.py <idle|listening|thinking|speaking>

Wyoming Satellite runs event commands with the event JSON on stdin; stdin is
drained and ignored. Failures are swallowed (exit 0) so a lamp problem can never
interrupt voice processing.
"""
import socket
import sys

DEFAULT_HOST = "192.168.101.254"
DEFAULT_PORT = 9010
TIMEOUT = 1.5


def main() -> int:
    state = sys.argv[1] if len(sys.argv) > 1 else "idle"
    host = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_HOST
    port = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_PORT

    # Drain the satellite event payload without blocking when stdin stays open.
    try:
        if not sys.stdin.isatty():
            import select

            while select.select([sys.stdin], [], [], 0.2)[0]:
                if not sys.stdin.read(65536):
                    break
    except Exception:
        pass

    try:
        with socket.create_connection((host, port), timeout=TIMEOUT) as sock:
            sock.sendall(
                f"GET /state?name={state} HTTP/1.0\r\nHost: {host}\r\n\r\n".encode()
            )
            sock.recv(256)
    except Exception as exc:  # lamp is best-effort only
        print(f"led-state: {state} -> {host}:{port} failed: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
