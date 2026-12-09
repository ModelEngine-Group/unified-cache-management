"""Local metadata RPC for the workers of a shared SGLang Cache domain."""

import json
import secrets
import socket
from socketserver import StreamRequestHandler, ThreadingTCPServer
from threading import Lock, Thread

from ucm.logger import init_logger

logger = init_logger(__name__)

_MAX_MESSAGE = 64 << 20
_REMOTE_METHODS = {
    "lookup": 1,
    "lookup_on_prefix": 1,
    "lookup_on_reverse": 1,
    "prepare_load": 1,
    "finish_load": 2,
    "prepare_dump": 2,
    "finish_dump": 3,
    "prepare_prefetch": 1,
    "finish_prefetch": 2,
}


def _block_ids(keys):
    return dict.fromkeys(keys[i : i + 16] for i in range(0, len(keys), 16))


class SchedulerOwner:
    """Serialize metadata calls and hold one native dump window per block."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.lock = Lock()
        self.dumps = {}

    def call(self, method, *args):
        with self.lock:
            if method == "prepare_dump":
                return self._prepare_dump(*args)
            if method == "finish_dump":
                return self._finish_dump(*args)
            return getattr(self.scheduler, method)(*args)

    def _prepare_dump(self, keys, batch_id):
        keys = _block_ids(keys)
        if any(
            key in self.dumps and (batch_id is None or self.dumps[key][0] != batch_id)
            for key in keys
        ):
            raise RuntimeError("A block is already reserved by another dump batch")
        fresh = b"".join(key for key in keys if key not in self.dumps)
        if fresh:
            self.scheduler.prepare_dump(fresh)
        for key in keys:
            _, count, success = self.dumps.get(key, (batch_id, 0, True))
            self.dumps[key] = (batch_id, count + 1, success)

    def _finish_dump(self, keys, success, batch_id):
        keys = _block_ids(keys)
        if any(key not in self.dumps or self.dumps[key][0] != batch_id for key in keys):
            raise RuntimeError("No active dump window for one or more block IDs")
        finished, failed = [], []
        for key in keys:
            _, count, previous = self.dumps[key]
            verdict = previous and success
            if count > 1:
                self.dumps[key] = (batch_id, count - 1, verdict)
            else:
                del self.dumps[key]
                (finished if verdict else failed).append(key)
        if finished:
            self.scheduler.finish_dump(b"".join(finished), True)
        if failed:
            self.scheduler.finish_dump(b"".join(failed), False)


def _read_message(stream):
    line = stream.readline(_MAX_MESSAGE + 1)
    if not line.endswith(b"\n") or len(line) > _MAX_MESSAGE:
        raise ValueError("Invalid metadata RPC frame")
    return json.loads(line)


class _Handler(StreamRequestHandler):
    timeout = 30

    def handle(self):
        try:
            token, method, arguments = _read_message(self.rfile)
            if not isinstance(token, str) or not secrets.compare_digest(
                token.encode(), self.server.token
            ):
                return
            if (
                not isinstance(method, str)
                or method not in _REMOTE_METHODS
                or not isinstance(arguments, list)
                or len(arguments) != _REMOTE_METHODS[method]
            ):
                raise ValueError("Invalid metadata RPC operation")
            keys, *parameters = arguments
            if not isinstance(keys, str) or len(keys) % 32:
                raise ValueError("Invalid metadata RPC block IDs")
            keys = bytes.fromhex(keys)
            if len(keys) * 2 != len(arguments[0]):
                raise ValueError("Invalid metadata RPC block IDs")
            if method.startswith("finish_") and type(parameters[0]) is not bool:
                raise ValueError("Invalid metadata RPC completion status")
            if method.endswith("_dump"):
                batch_id = parameters[-1]
                if batch_id is not None and (type(batch_id) is not int or batch_id <= 0):
                    raise ValueError("Invalid metadata RPC dump batch ID")
        except (OSError, ValueError, TypeError):
            return
        try:
            result = self.server.owner.call(method, keys, *parameters)
            if method == "lookup":
                result = (result[0].hex(), result[1])
            elif method == "prepare_prefetch":
                result = result.hex()
            reply = (True, result)
        except Exception as error:
            # Authenticated peers need the native reason to handle rejection.
            reply = (False, str(error))
        try:
            self.wfile.write(json.dumps(reply).encode() + b"\n")
        except OSError:
            logger.warning("SGLang UCM metadata RPC peer disconnected before receipt")


class SchedulerServer:
    def __init__(self, owner):
        self.server = ThreadingTCPServer(("127.0.0.1", 0), _Handler)
        self.server.owner = owner
        self.server.token = secrets.token_hex(32).encode()
        self.thread = Thread(
            target=self.server.serve_forever, name="ucm-v2-scheduler", daemon=True
        )
        self.thread.start()

    @property
    def endpoint(self):
        return self.server.server_address[1], self.server.token.decode()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


class SchedulerClient:
    def __init__(self, endpoint):
        self.port, self.token = endpoint

    def call(self, method, keys, *parameters):
        request = json.dumps((self.token, method, (keys.hex(), *parameters))).encode() + b"\n"
        if len(request) > _MAX_MESSAGE:
            raise ValueError("Metadata RPC request is too large")
        with socket.create_connection(("127.0.0.1", self.port), timeout=30) as sock:
            sock.sendall(request)
            # Do not time out an admitted metadata mutation while it is running.
            sock.settimeout(None)
            with sock.makefile("rb") as response:
                success, result = _read_message(response)
        if not success:
            raise RuntimeError(result)
        if method == "lookup":
            return bytes.fromhex(result[0]), result[1]
        if method in {"lookup_on_prefix", "lookup_on_reverse"}:
            return tuple(result)
        if method == "prepare_prefetch":
            return bytes.fromhex(result)
        return result
