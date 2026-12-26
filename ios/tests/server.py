"""Serves test files in ranges and misbehaves on request. Prints its port.

/<test>/<size>?fault=value&...   the file, see `fault` below
/<test>/log                      the ranges asked for so far, as JSON
"""
import functools, json, random, re, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit

LOG, USED, LOCK = {}, set(), threading.Lock()


@functools.lru_cache
def content(size):
    return random.Random(size).randbytes(size)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_GET(self):
        url = urlsplit(self.path)
        _, test, name = url.path.split("/")
        if name == "log":
            return self.answer(200, json.dumps(LOG.get(test, [])).encode())
        size, faults = int(name), dict(parse_qsl(url.query))
        data = content(size)
        match = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        first = int(match[1]) if match else 0
        last = int(match[2]) if match and match[2] else size - 1
        entry = {"first": first, "last": last, "sent": 0}
        with LOCK:
            LOG.setdefault(test, []).append(entry)

        def fault(name):
            """`name=offset` happens once, to the request that covers that offset."""
            with LOCK:
                if name not in faults or not first <= int(faults[name]) <= last or (test, name) in USED:
                    return False
                USED.add((test, name))
                return True

        for status in (403, 429, 503):
            if fault(str(status)):
                return self.answer(status, b"no", {"Retry-After": "1"})
        if "norange" in faults:
            first, last, match = 0, size - 1, None
        body = bytearray(data[first : last + 1])
        if fault("corrupt"):
            body[int(faults["corrupt"]) - first] ^= 1
        if fault("short"):
            body = body[:-1]
        headers = {"ETag": '"x"', "Accept-Ranges": "none" if "norange" in faults else "bytes"}
        if match:
            headers["Content-Range"] = f"bytes {first}-{last}/{size}"
        self.answer(206 if match else 200, body, headers, entry, float(faults.get("rate", 0)), fault("drop"))

    def answer(self, status, body, headers={}, entry=None, rate=0, drop=False):
        self.send_response(status)
        for key, value in {**headers, "Content-Length": len(body)}.items():
            self.send_header(key, str(value))
        self.end_headers()
        if drop:
            body = body[: len(body) // 2]
        for at in range(0, len(body), 16384):
            part = body[at : at + 16384]
            try:
                self.wfile.write(part)
            except OSError:
                break
            if entry:
                entry["sent"] += len(part)
            if rate:
                time.sleep(len(part) / rate)
        if drop:
            self.close_connection = True


class Server(ThreadingHTTPServer):
    def handle_error(self, *_):
        pass  # Clients that hang up are part of the tests.


server = Server(("127.0.0.1", 0), Handler)
print(server.server_port, flush=True)
server.serve_forever()
