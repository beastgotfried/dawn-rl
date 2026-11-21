"""Read-only, loopback HTTP server for saved neural-network telemetry.

This module never creates a policy, calls an optimizer, or accesses a device.
The producer publishes a complete NPZ before atomically replacing latest.json.
Each cached manifest is bound to its own immutable archive bytes, so a browser
cannot accidentally combine layer metadata and values from different updates.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import threading
from typing import Any
from urllib.parse import parse_qs, urlsplit
import zipfile

import numpy as np

from .neuron_graph import NeuronGraphError, incoming_neuron


MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_ARCHIVE_BYTES = 128 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
MAX_TENSOR_BYTES = 64 * 1024 * 1024
MAX_PAGE_VALUES = 65_536
SNAPSHOT_ID = re.compile(r"[0-9a-fA-F]{1,128}\Z")
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}


class DashboardError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _corrupt(message: str) -> DashboardError:
    return DashboardError(503, "corrupt_source", message)


def _read_regular(directory: Path, name: str, limit: int) -> bytes:
    """Read only a regular immediate child, without following file symlinks."""
    if not name or Path(name).name != name or name in {".", ".."}:
        raise _corrupt("Telemetry contains an unsafe filename")
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
        with os.fdopen(descriptor, "rb") as handle:
            details = os.fstat(handle.fileno())
            if not stat.S_ISREG(details.st_mode) or details.st_size > limit:
                raise _corrupt("Telemetry file is not regular or exceeds its size limit")
            result = handle.read(limit + 1)
            if len(result) > limit:
                raise _corrupt("Telemetry file exceeds its size limit")
            return result
    finally:
        os.close(directory_fd)


def _reject_json_constant(value: str):
    raise ValueError(f"nonfinite JSON value {value}")


def _validate_manifest(value: object) -> dict:
    if not isinstance(value, dict) or type(value.get("schema_version")) is not int or value["schema_version"] != 1:
        raise _corrupt("Unsupported telemetry schema")
    identifier = value.get("snapshot_id")
    if not isinstance(identifier, str) or SNAPSHOT_ID.fullmatch(identifier) is None:
        raise _corrupt("Invalid snapshot identifier")
    if value.get("arrays_file") != f"snapshot-{identifier}.npz":
        raise _corrupt("Snapshot archive filename does not match its identifier")
    if value.get("mode") not in {"offline", "training", "evaluation"}:
        raise _corrupt("Invalid telemetry mode")
    if not isinstance(value.get("created_at_utc"), str):
        raise _corrupt("Telemetry timestamp is missing")
    tensors = value.get("tensors")
    if not isinstance(tensors, dict) or not tensors or len(tensors) > 4096:
        raise _corrupt("Invalid tensor inventory")
    for key, metadata in tensors.items():
        if not isinstance(key, str) or not key or len(key) > 512 or "\x00" in key or not isinstance(metadata, dict):
            raise _corrupt("Invalid tensor metadata")
        shape = metadata.get("shape")
        if (not isinstance(shape, list) or len(shape) > 8
                or any(type(size) is not int or size < 0 or size > MAX_TENSOR_BYTES for size in shape)):
            raise _corrupt("Invalid tensor shape")
        count = metadata.get("count")
        if type(count) is not int or count != math.prod(shape) or count > MAX_TENSOR_BYTES:
            raise _corrupt("Tensor size does not match its shape")
        if not isinstance(metadata.get("dtype"), str):
            raise _corrupt("Tensor dtype must be explicitly named")
        try:
            dtype = np.dtype(metadata.get("dtype"))
        except (TypeError, ValueError):
            raise _corrupt("Unsupported tensor dtype") from None
        if dtype.kind not in "biuf" or count * dtype.itemsize > MAX_TENSOR_BYTES:
            raise _corrupt("Tensor dtype or size is unsupported")
    graph = value.get("graph")
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("edges"), list):
        raise _corrupt("Network graph is missing")
    if len(graph["nodes"]) > 10_000 or len(graph["edges"]) > 50_000:
        raise _corrupt("Network graph exceeds its size limit")
    node_ids = set()
    for node in graph["nodes"]:
        if (not isinstance(node, dict) or not isinstance(node.get("id"), str)
                or not node["id"] or node["id"] in node_ids):
            raise _corrupt("Network graph contains invalid or duplicate node IDs")
        node_ids.add(node["id"])
        mappings = node.get("tensors", {})
        if not isinstance(mappings, dict) or any(key not in tensors for key in mappings.values()):
            raise _corrupt("Network node references an unknown tensor")
    for edge in graph["edges"]:
        if (not isinstance(edge, dict) or edge.get("source") not in node_ids
                or edge.get("target") not in node_ids or edge.get("kind") not in {"data", "residual"}):
            raise _corrupt("Network graph contains an invalid edge")
    return value


def _validate_archive(raw: bytes, tensors: dict) -> None:
    """Inspect bounded NPY headers before NumPy may allocate tensor storage."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]
            if len(names) != len(set(names)) or set(names) != {f"{key}.npy" for key in tensors}:
                raise _corrupt("Snapshot archive and tensor inventory disagree")
            if sum(entry.file_size for entry in entries) > MAX_UNCOMPRESSED_BYTES:
                raise _corrupt("Snapshot archive exceeds its uncompressed size limit")
            for key, metadata in tensors.items():
                entry = archive.getinfo(f"{key}.npy")
                if entry.file_size > MAX_TENSOR_BYTES + 16_384:
                    raise _corrupt("Snapshot tensor exceeds its size limit")
                with archive.open(entry) as handle:
                    version = np.lib.format.read_magic(handle)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(handle)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(handle)
                    else:
                        raise _corrupt("Unsupported NPY tensor format")
                    if (list(shape) != metadata["shape"] or dtype != np.dtype(metadata["dtype"])
                            or dtype.kind not in "biuf"):
                        raise _corrupt("Snapshot tensor header disagrees with its metadata")
                    expected_bytes = metadata["count"] * dtype.itemsize
                    if entry.file_size - handle.tell() != expected_bytes:
                        raise _corrupt("Snapshot tensor payload has an invalid length")
    except DashboardError:
        raise
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile, RuntimeError, NotImplementedError):
        raise _corrupt("Snapshot archive is unreadable") from None


@dataclass(frozen=True)
class _Snapshot:
    manifest: dict
    archive: bytes
    manifest_digest: str


class SnapshotStore:
    """Small synchronized cache of complete, immutable snapshot publications."""

    def __init__(self, run_dir: str | Path, *, cache_size: int = 3):
        if type(cache_size) is not int or not 1 <= cache_size <= 3:
            raise ValueError("cache_size must be between one and three")
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.cache_size = cache_size
        self._lock = threading.RLock()
        self._cache: OrderedDict[str, _Snapshot] = OrderedDict()
        self._latest_digest: str | None = None
        self._latest_id: str | None = None

    def _refresh(self) -> _Snapshot | None:
        try:
            raw = _read_regular(self.run_dir, "latest.json", MAX_MANIFEST_BYTES)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            raise _corrupt("Cannot read telemetry manifest") from None
        digest = hashlib.sha256(raw).hexdigest()
        if digest == self._latest_digest and self._latest_id in self._cache:
            return self._cache[self._latest_id]
        try:
            manifest = _validate_manifest(json.loads(raw, parse_constant=_reject_json_constant))
        except DashboardError:
            raise
        except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError):
            raise _corrupt("Telemetry manifest is not valid JSON data") from None
        identifier = manifest["snapshot_id"]
        previous = self._cache.get(identifier)
        if previous is not None:
            if digest != previous.manifest_digest:
                raise _corrupt("Snapshot identifier was reused for different metadata")
            snapshot = previous
        else:
            try:
                archive = _read_regular(self.run_dir, manifest["arrays_file"], MAX_ARCHIVE_BYTES)
            except (OSError, ValueError):
                raise _corrupt("Published snapshot archive is unavailable") from None
            _validate_archive(archive, manifest["tensors"])
            snapshot = _Snapshot(manifest, archive, digest)
        self._cache[identifier] = snapshot
        self._cache.move_to_end(identifier)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        self._latest_digest, self._latest_id = digest, identifier
        return snapshot

    def state(self) -> dict:
        with self._lock:
            latest = self._refresh()
            if latest is None:
                return {"schema_version": 1, "status": "waiting", "message": "Waiting for model telemetry"}
            return latest.manifest

    def _snapshot(self, identifier: str) -> _Snapshot:
        if not isinstance(identifier, str) or SNAPSHOT_ID.fullmatch(identifier) is None:
            raise DashboardError(400, "invalid_request", "snapshot must be a hexadecimal identifier")
        with self._lock:
            snapshot = self._cache.get(identifier)
            if snapshot is None:
                self._refresh()
                snapshot = self._cache.get(identifier)
            if snapshot is None:
                raise DashboardError(409, "snapshot_unavailable", "Snapshot unavailable; refresh the current state")
            return snapshot

    def tensor(self, identifier: str, key: str, *, offset: int = 0, limit: int = 4096) -> dict:
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MAX_PAGE_VALUES:
            raise DashboardError(400, "invalid_request", "offset must be nonnegative and limit must be 1–65536")
        snapshot = self._snapshot(identifier)
        metadata = snapshot.manifest["tensors"].get(key)
        if metadata is None:
            raise DashboardError(404, "tensor_not_found", "Tensor is not present in this snapshot")
        if offset > metadata["count"]:
            raise DashboardError(400, "invalid_request", "offset exceeds the tensor size")
        try:
            with np.load(io.BytesIO(snapshot.archive), allow_pickle=False) as arrays:
                tensor = arrays[key]
                page = tensor.reshape(-1)[offset:offset + limit]
                values = page.tolist()
                if tensor.dtype.kind == "f":
                    values = [value if math.isfinite(value) else None for value in values]
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
            raise _corrupt("Snapshot tensor payload cannot be read") from None
        return {
            "snapshot_id": identifier, "key": key, "shape": metadata["shape"],
            "count": metadata["count"], "offset": offset, "values": values,
            "returned": len(values), "has_more": offset + len(values) < metadata["count"],
        }

    def archive(self, identifier: str) -> bytes:
        return self._snapshot(identifier).archive

    def neuron(self, identifier: str, node: str, index: int, *, offset: int = 0, limit: int = 512) -> dict:
        snapshot = self._snapshot(identifier)
        try:
            with np.load(io.BytesIO(snapshot.archive), allow_pickle=False) as arrays:
                return incoming_neuron(snapshot.manifest, arrays, node, index, offset=offset, limit=limit)
        except NeuronGraphError as error:
            code = {400: "invalid_request", 404: "node_not_found", 503: "corrupt_source"}[error.status]
            raise DashboardError(error.status, code, str(error)) from None
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
            raise _corrupt("Snapshot neuron payload cannot be read") from None


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def __init__(self, run_dir: str | Path, *, host: str = "127.0.0.1", port: int = 8765,
                 static_dir: str | Path | None = None):
        if host not in {"127.0.0.1", "localhost"}:
            raise ValueError("dashboard must bind a loopback host")
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("port must be an integer from 0 to 65535")
        self.store = SnapshotStore(run_dir)
        self.static_dir = (Path(static_dir).resolve() if static_dir is not None
                           else Path(__file__).resolve().with_name("dashboard_static"))
        super().__init__((host, port), DashboardHandler)


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Queries include tensor names and are unnecessary for normal operation.
        return

    def _send(self, status: int, body: bytes, content_type: str, *, filename: str | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'")
        if filename is not None:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _json(self, status: int, value: dict):
        self._send(status, json.dumps(value, allow_nan=False, separators=(",", ":")).encode(), "application/json; charset=utf-8")

    def _validate_host(self):
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or any(character.isspace() for character in hosts[0]):
            raise DashboardError(403, "invalid_host", "A local dashboard Host header is required")
        try:
            host = urlsplit("http://" + hosts[0])
            valid = (host.hostname in {"localhost", "127.0.0.1"}
                     and host.port == self.server.server_port and not host.username
                     and not host.password and not host.path and not host.query and not host.fragment)
        except ValueError:
            valid = False
        if not valid:
            raise DashboardError(403, "invalid_host", "Dashboard accepts local hostnames only")

    @staticmethod
    def _query_values(query: str, allowed: set[str], required: set[str]) -> dict[str, str]:
        try:
            parsed = parse_qs(query, keep_blank_values=True, strict_parsing=True, max_num_fields=8)
        except ValueError:
            raise DashboardError(400, "invalid_request", "Malformed query parameters") from None
        if set(parsed) - allowed or not required.issubset(parsed) or any(len(value) != 1 or not value[0] for value in parsed.values()):
            raise DashboardError(400, "invalid_request", "Missing, duplicate, empty, or unknown query parameters")
        return {key: value[0] for key, value in parsed.items()}

    def do_GET(self):
        try:
            self._validate_host()
            request = urlsplit(self.path)
            if request.scheme or request.netloc or request.fragment:
                raise DashboardError(400, "invalid_request", "Only local request paths are supported")
            if request.path in STATIC_FILES:
                if request.query:
                    raise DashboardError(400, "invalid_request", "Static asset queries are unsupported")
                name, mime_type = STATIC_FILES[request.path]
                try:
                    contents = _read_regular(self.server.static_dir, name, 4 * 1024 * 1024)
                except (OSError, ValueError):
                    raise DashboardError(503, "asset_unavailable", "Dashboard static asset is unavailable") from None
                self._send(200, contents, mime_type)
            elif request.path == "/api/state":
                self._query_values(request.query, set(), set())
                self._json(200, self.server.store.state())
            elif request.path == "/api/tensor":
                query = self._query_values(request.query, {"snapshot", "key", "offset", "limit"}, {"snapshot", "key"})
                try:
                    offset, limit = int(query.get("offset", "0")), int(query.get("limit", "4096"))
                except ValueError:
                    raise DashboardError(400, "invalid_request", "offset and limit must be integers") from None
                self._json(200, self.server.store.tensor(query["snapshot"], query["key"], offset=offset, limit=limit))
            elif request.path == "/api/arrays":
                query = self._query_values(request.query, {"snapshot"}, {"snapshot"})
                archive = self.server.store.archive(query["snapshot"])
                self._send(200, archive, "application/octet-stream", filename=f'snapshot-{query["snapshot"]}.npz')
            elif request.path == "/api/neuron":
                query = self._query_values(request.query, {"snapshot", "node", "index", "offset", "limit"}, {"snapshot", "node", "index"})
                try:
                    index, offset, limit = int(query["index"]), int(query.get("offset", "0")), int(query.get("limit", "512"))
                except ValueError:
                    raise DashboardError(400, "invalid_request", "index, offset and limit must be integers") from None
                self._json(200, self.server.store.neuron(query["snapshot"], query["node"], index, offset=offset, limit=limit))
            else:
                raise DashboardError(404, "not_found", "Dashboard resource not found")
        except DashboardError as error:
            self._json(error.status, {"status": "error", "code": error.code, "message": error.message})
        except (ValueError, TypeError, OverflowError):
            self._json(503, {"status": "error", "code": "corrupt_source", "message": "Telemetry cannot be serialized"})

    do_HEAD = do_GET

    def _read_only(self):
        self.close_connection = True
        self._json(405, {"status": "error", "code": "read_only", "message": "Dashboard supports GET and HEAD only"})

    do_POST = _read_only
    do_PUT = _read_only
    do_PATCH = _read_only
    do_DELETE = _read_only
    do_OPTIONS = _read_only


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve read-only local neural-network telemetry")
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory published by NetworkRecorder")
    parser.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    with DashboardServer(args.run_dir, host=args.host, port=args.port) as server:
        print(f"Read-only network dashboard: http://127.0.0.1:{server.server_port}", flush=True)
        print(f"Telemetry directory: {server.store.run_dir}", flush=True)
        print("This server does not start or control training. Press Ctrl+C to stop it.", flush=True)
        try:
            server.serve_forever(poll_interval=0.25)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
