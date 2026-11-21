from contextlib import contextmanager
from http.client import HTTPConnection
import io
import json
from pathlib import Path
import threading
from urllib.parse import urlencode
import zipfile

import numpy as np
import pytest

from dawn_rl.dashboard import DashboardError, DashboardServer, SnapshotStore, MAX_PAGE_VALUES


def write_snapshot(root: Path, identifier="a1", values=None, *, write_latest=True):
    root.mkdir(parents=True, exist_ok=True)
    arrays = {"activation.layer": np.arange(12, dtype=np.float32).reshape(1, 3, 2, 2),
              "weight.layer": np.asarray([0.5, -0.25, 0], dtype=np.float32)}
    if values is not None:
        arrays["activation.layer"] = np.asarray(values)
    tensors = {
        key: {"shape": list(array.shape), "dtype": str(array.dtype), "count": array.size,
              "min": None, "max": None, "nonfinite_count": int((~np.isfinite(array)).sum()),
              "kind": key.split(".")[0], "node_id": "layer"}
        for key, array in arrays.items()
    }
    manifest = {
        "schema_version": 1, "snapshot_id": identifier,
        "arrays_file": f"snapshot-{identifier}.npz", "created_at_utc": "2026-11-21T12:00:00+00:00",
        "mode": "offline", "model": {"type": "test", "parameter_count": 3, "activation_value_count": arrays["activation.layer"].size},
        "sample": {"description": "server fixture", "history_valid_frames": 1},
        "graph": {"nodes": [{"id": "layer", "label": "Layer", "op": "Linear", "branch": "screen",
                             "tensors": {"activation": "activation.layer", "weight": "weight.layer"}}], "edges": []},
        "tensors": tensors, "images": {}, "policy": {}, "metrics": {}, "history": [], "notes": [],
    }
    np.savez_compressed(root / manifest["arrays_file"], **arrays)
    if write_latest:
        (root / "latest.json").write_text(json.dumps(manifest))
    return manifest


@contextmanager
def running_server(run_dir: Path, static_dir: Path):
    server = DashboardServer(run_dir, port=0, static_dir=static_dir)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)
        assert not thread.is_alive()


@pytest.fixture
def assets(tmp_path):
    directory = tmp_path / "static"
    directory.mkdir()
    (directory / "index.html").write_text("<!doctype html><title>Dashboard fixture</title>")
    (directory / "app.js").write_text("'use strict';")
    (directory / "styles.css").write_text("body{color:inherit}")
    return directory


def request(server, path, *, method="GET", host=None):
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    try:
        headers = {} if host is None else {"Host": host}
        connection.request(method, path, headers=headers)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def query_tensor(server, identifier="a1", key="activation.layer", **kwargs):
    status, headers, raw = request(server, "/api/tensor?" + urlencode({"snapshot": identifier, "key": key, **kwargs}))
    return status, json.loads(raw)


def test_missing_run_directory_waits_without_creating_it(tmp_path, assets):
    run_dir = tmp_path / "not-created"
    with running_server(run_dir, assets) as server:
        status, headers, raw = request(server, "/api/state")
    assert status == 200
    assert json.loads(raw) == {"schema_version": 1, "status": "waiting", "message": "Waiting for model telemetry"}
    assert not run_dir.exists()
    assert headers["Cache-Control"] == "no-store"
    assert "Access-Control-Allow-Origin" not in headers


def test_state_and_tensor_pages_match_the_published_snapshot(tmp_path, assets):
    run_dir = tmp_path / "run"
    manifest = write_snapshot(run_dir)
    with running_server(run_dir, assets) as server:
        status, _, raw = request(server, "/api/state")
        assert status == 200 and json.loads(raw) == manifest
        status, page = query_tensor(server, offset=3, limit=5)
        assert status == 200
        assert page == {"snapshot_id": "a1", "key": "activation.layer", "shape": [1, 3, 2, 2],
                        "count": 12, "offset": 3, "values": [3., 4., 5., 6., 7.], "returned": 5, "has_more": True}
        status, final = query_tensor(server, offset=11)
        assert final["values"] == [11.] and not final["has_more"]
        status, end = query_tensor(server, offset=12)
        assert status == 200 and end["returned"] == 0 and not end["has_more"]


def test_nonfinite_values_are_json_null_and_metadata_retains_count(tmp_path, assets):
    run_dir = tmp_path / "run"
    write_snapshot(run_dir, values=np.array([1, np.nan, np.inf, -np.inf], dtype=np.float32))
    with running_server(run_dir, assets) as server:
        status, page = query_tensor(server)
        assert status == 200 and page["values"] == [1, None, None, None]
        status, _, raw = request(server, "/api/state")
        assert json.loads(raw)["tensors"]["activation.layer"]["nonfinite_count"] == 3


@pytest.mark.parametrize("arguments", [
    {"offset": -1}, {"offset": 13}, {"limit": 0}, {"limit": -2}, {"limit": MAX_PAGE_VALUES + 1},
    {"offset": "nan"}, {"limit": "2.5"},
])
def test_invalid_tensor_page_bounds_are_rejected(tmp_path, assets, arguments):
    run_dir = tmp_path / "run"
    write_snapshot(run_dir)
    with running_server(run_dir, assets) as server:
        status, page = query_tensor(server, **arguments)
        assert status == 400 and page["code"] == "invalid_request"


@pytest.mark.parametrize("path", [
    "/api/tensor", "/api/tensor?snapshot=a1", "/api/tensor?snapshot=a1&key=",
    "/api/tensor?snapshot=a1&key=x&key=y", "/api/tensor?snapshot=a1&key=x&unexpected=y",
    "/api/state?file=secret", "/api/arrays", "/app.js?file=secret",
])
def test_unknown_missing_or_duplicate_parameters_are_rejected(tmp_path, assets, path):
    with running_server(tmp_path / "run", assets) as server:
        status, _, raw = request(server, path)
        assert status == 400 and json.loads(raw)["code"] == "invalid_request"


def test_unknown_tensor_and_snapshot_are_distinct_failures(tmp_path, assets):
    run_dir = tmp_path / "run"
    write_snapshot(run_dir)
    with running_server(run_dir, assets) as server:
        assert query_tensor(server, key="missing")[0] == 404
        assert query_tensor(server, identifier="b2")[0] == 409
        assert query_tensor(server, identifier="../latest.json")[0] == 400


def test_archives_download_exact_bytes_without_any_training_route(tmp_path, assets):
    run_dir = tmp_path / "run"
    write_snapshot(run_dir)
    expected = (run_dir / "snapshot-a1.npz").read_bytes()
    with running_server(run_dir, assets) as server:
        status, headers, raw = request(server, "/api/arrays?snapshot=a1")
        assert status == 200 and raw == expected
        assert headers["Content-Type"] == "application/octet-stream"
        assert headers["Content-Disposition"] == 'attachment; filename="snapshot-a1.npz"'
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            status, _, raw = request(server, "/api/train", method=method)
            assert status == 405 and json.loads(raw)["code"] == "read_only"
        assert request(server, "/api/train")[0] == 404


def test_old_snapshot_stays_consistent_when_new_snapshot_replaces_files(tmp_path, assets):
    run_dir = tmp_path / "run"
    write_snapshot(run_dir)
    with running_server(run_dir, assets) as server:
        assert request(server, "/api/state")[0] == 200
        write_snapshot(run_dir, "b2", values=np.full((1, 3, 2, 2), 99, dtype=np.float32))
        (run_dir / "snapshot-a1.npz").unlink()
        status, _, raw = request(server, "/api/state")
        assert json.loads(raw)["snapshot_id"] == "b2"
        assert query_tensor(server, "a1")[1]["values"] == list(range(12))
        assert query_tensor(server, "b2")[1]["values"] == [99] * 12


def test_snapshot_cache_is_bounded_and_eviction_requires_refresh(tmp_path):
    run_dir = tmp_path / "run"
    store = SnapshotStore(run_dir)
    for identifier in ("a1", "b2", "c3", "d4"):
        write_snapshot(run_dir, identifier)
        assert store.state()["snapshot_id"] == identifier
    assert len(store._cache) == 3
    with pytest.raises(DashboardError) as error:
        store.tensor("a1", "activation.layer")
    assert error.value.status == 409
    assert store.tensor("d4", "activation.layer")["values"] == list(range(12))


def test_reused_snapshot_identifier_with_different_metadata_is_corrupt(tmp_path, assets):
    run_dir = tmp_path / "run"
    write_snapshot(run_dir)
    with running_server(run_dir, assets) as server:
        assert request(server, "/api/state")[0] == 200
        write_snapshot(run_dir, values=np.zeros((3, 4), dtype=np.float32))
        status, _, raw = request(server, "/api/state")
        assert status == 503 and json.loads(raw)["code"] == "corrupt_source"
        # Already-published bytes remain bound to the old manifest, never mixed.
        assert query_tensor(server)[1]["values"] == list(range(12))


@pytest.mark.parametrize("path", ["/../latest.json", "/%2e%2e/latest.json", "/latest.json", "/snapshot-a1.npz", "/.env"])
def test_static_routes_cannot_browse_the_filesystem(tmp_path, assets, path):
    with running_server(tmp_path, assets) as server:
        assert request(server, path)[0] == 404


@pytest.mark.parametrize("path,expected", [
    ("/", "text/html; charset=utf-8"), ("/app.js", "text/javascript; charset=utf-8"),
    ("/styles.css", "text/css; charset=utf-8"),
])
def test_packaged_asset_mime_types_and_head(tmp_path, assets, path, expected):
    with running_server(tmp_path, assets) as server:
        status, headers, raw = request(server, path)
        assert status == 200 and headers["Content-Type"] == expected and raw
        status, head_headers, head_body = request(server, path, method="HEAD")
        assert status == 200 and head_body == b""
        assert head_headers["Content-Length"] == headers["Content-Length"]


@pytest.mark.parametrize("unsafe", ["../outside.npz", "/tmp/outside.npz", "snapshot-b2.npz"])
def test_manifest_cannot_select_arbitrary_archive_paths(tmp_path, assets, unsafe):
    run_dir = tmp_path / "run"
    manifest = write_snapshot(run_dir)
    manifest["arrays_file"] = unsafe
    (run_dir / "latest.json").write_text(json.dumps(manifest))
    with running_server(run_dir, assets) as server:
        status, _, raw = request(server, "/api/state")
        assert status == 503 and json.loads(raw)["code"] == "corrupt_source"


@pytest.mark.parametrize("target", ["manifest", "archive", "asset"])
def test_symlink_files_are_rejected(tmp_path, assets, target):
    run_dir = tmp_path / "run"
    write_snapshot(run_dir)
    path = {"manifest": run_dir / "latest.json", "archive": run_dir / "snapshot-a1.npz", "asset": assets / "index.html"}[target]
    outside = tmp_path / "outside"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    with running_server(run_dir, assets) as server:
        status, _, raw = request(server, "/" if target == "asset" else "/api/state")
        assert status == 503
        assert json.loads(raw)["code"] in {"corrupt_source", "asset_unavailable"}


@pytest.mark.parametrize("bad", ["{", '{"schema_version":NaN}', "[]"])
def test_corrupt_manifest_is_explicit_and_does_not_leak_parser_details(tmp_path, assets, bad):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "latest.json").write_text(bad)
    with running_server(run_dir, assets) as server:
        status, _, raw = request(server, "/api/state")
        result = json.loads(raw)
        assert status == 503 and result["code"] == "corrupt_source"
        assert str(run_dir) not in result["message"]


@pytest.mark.parametrize("defect", ["missing", "not_zip", "wrong_shape", "object", "duplicate"])
def test_invalid_archives_are_rejected_before_tensor_requests(tmp_path, assets, defect):
    run_dir = tmp_path / "run"
    manifest = write_snapshot(run_dir)
    archive_path = run_dir / manifest["arrays_file"]
    if defect == "missing":
        archive_path.unlink()
    elif defect == "not_zip":
        archive_path.write_bytes(b"not an archive")
    elif defect == "wrong_shape":
        np.savez(archive_path, **{"activation.layer": np.zeros((2, 6), dtype=np.float32), "weight.layer": np.zeros(3, dtype=np.float32)})
    elif defect == "object":
        np.savez(archive_path, **{"activation.layer": np.full((1, 3, 2, 2), object(), dtype=object), "weight.layer": np.zeros(3, dtype=np.float32)})
    else:
        with zipfile.ZipFile(archive_path, "a") as archive:
            with pytest.warns(UserWarning, match="Duplicate name"):
                archive.writestr("activation.layer.npy", b"duplicate")
    with running_server(run_dir, assets) as server:
        status, _, raw = request(server, "/api/state")
        assert status == 503 and json.loads(raw)["code"] == "corrupt_source"


def test_source_can_recover_after_corrupt_publication(tmp_path, assets):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "latest.json").write_text("partial publication")
    with running_server(run_dir, assets) as server:
        assert request(server, "/api/state")[0] == 503
        write_snapshot(run_dir)
        assert query_tensor(server)[0] == 200


def test_remote_hostname_and_nonloopback_bind_are_rejected(tmp_path, assets):
    with pytest.raises(ValueError, match="loopback"):
        DashboardServer(tmp_path, host="0.0.0.0", port=0)
    with running_server(tmp_path, assets) as server:
        status, _, raw = request(server, "/api/state", host=f"attacker.example:{server.server_port}")
        assert status == 403 and json.loads(raw)["code"] == "invalid_host"


def test_archive_download_is_a_complete_numpy_snapshot(tmp_path, assets):
    run_dir = tmp_path / "run"
    write_snapshot(run_dir)
    with running_server(run_dir, assets) as server:
        _, _, raw = request(server, "/api/arrays?snapshot=a1")
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["activation.layer"], np.arange(12).reshape(1, 3, 2, 2))


def test_neuron_api_returns_snapshot_bound_linear_connections(tmp_path, assets):
    run_dir = tmp_path / "run"
    manifest = write_snapshot(run_dir, values=np.array([[1, 2, 3]], dtype=np.float32))
    arrays = {"activation.layer": np.array([[1, 2, 3]], dtype=np.float32),
              "weight.layer": np.array([[2, 3, 4]], dtype=np.float32),
              "activation.output": np.array([[20]], dtype=np.float32)}
    for key, array in arrays.items():
        manifest["tensors"][key] = {"shape": list(array.shape), "dtype": str(array.dtype), "count": array.size}
    manifest["graph"] = {"nodes": [
        {"id": "input", "op": "Input", "tensors": {"activation": "activation.layer"}},
        {"id": "output", "op": "Linear", "attributes": {"in_features": 3, "out_features": 1},
         "tensors": {"activation": "activation.output", "weight": "weight.layer"}},
    ], "edges": [{"source": "input", "target": "output", "kind": "data"}]}
    np.savez(run_dir / manifest["arrays_file"], **arrays)
    (run_dir / "latest.json").write_text(json.dumps(manifest))
    with running_server(run_dir, assets) as server:
        path = "/api/neuron?snapshot=a1&node=output&index=0&offset=1&limit=2"
        status, _, raw = request(server, path)
        result = json.loads(raw)
        assert status == 200 and result["supported"]
        assert result["total_connections"] == 3 and result["returned"] == 2 and not result["has_more"]
        assert [edge["weight"] for edge in result["connections"]] == [3, 4]
        assert [edge["contribution"] for edge in result["connections"]] == [6, 12]
        assert request(server, "/api/neuron?snapshot=a1&node=output&index=1")[0] == 400
        assert request(server, "/api/neuron?snapshot=a1&node=missing&index=0")[0] == 404
        assert request(server, "/api/neuron?snapshot=a1&node=output&index=0&limit=4097")[0] == 400
        assert request(server, "/api/neuron?snapshot=b2&node=output&index=0")[0] == 409
        assert request(server, "/api/neuron?snapshot=a1&node=output&index=nan")[0] == 400
        status, _, raw = request(server, "/api/neuron?snapshot=a1&node=input&index=0")
        assert status == 200 and not json.loads(raw)["supported"]
