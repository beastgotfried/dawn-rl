import copy

import numpy as np
import pytest

from dawn_rl.neuron_graph import NeuronGraphError, incoming_neuron


def fixture(op="Linear", inputs=None, weight=None, output=None, bias=None, attributes=None):
    arrays = {
        "input": np.array([[1., 2., 3.]], dtype=np.float32) if inputs is None else inputs,
        "weight": np.array([[0.5, -1, 2], [1, 2, 3]], dtype=np.float32) if weight is None else weight,
        "output": np.array([[4.75, 14.5]], dtype=np.float32) if output is None else output,
    }
    if bias is not None:
        arrays["bias"] = bias
    mappings = {"activation": "output", "weight": "weight"}
    if bias is not None:
        mappings["bias"] = "bias"
    manifest = {
        "snapshot_id": "a1",
        "graph": {
            "nodes": [{"id": "input", "op": "Input", "tensors": {"activation": "input"}},
                      {"id": "output", "op": op, "tensors": mappings,
                       "attributes": {"in_features": 3, "out_features": 2} if attributes is None else attributes}],
            "edges": [{"source": "input", "target": "output", "kind": "data"}],
        },
    }
    return manifest, arrays


def test_linear_connections_reconstruct_the_selected_output_and_bias():
    manifest, arrays = fixture(bias=np.array([0.25, 0.5], dtype=np.float32))
    for index in (0, 1):
        result = incoming_neuron(manifest, arrays, "output", index)
        assert result["supported"] and result["coordinates"] == [0, index]
        assert result["total_connections"] == result["returned"] == 3
        assert [edge["source_index"] for edge in result["connections"]] == [0, 1, 2]
        assert [edge["coordinates"] for edge in result["connections"]] == [[0, 0], [0, 1], [0, 2]]
        assert all(edge["source_node"] == "input" and not edge["padding"] for edge in result["connections"])
        assert sum(edge["contribution"] for edge in result["connections"]) + result["bias"] == pytest.approx(result["value"])


def test_linear_can_page_every_input_weight_without_sampling_connections():
    inputs = np.arange(5760, dtype=np.float32).reshape(1, -1) / 5760
    weight = np.full((2, 5760), 0.25, dtype=np.float32)
    manifest, arrays = fixture(inputs=inputs, weight=weight, output=inputs @ weight.T,
                               attributes={"in_features": 5760, "out_features": 2})
    pages = [incoming_neuron(manifest, arrays, "output", 1, offset=offset, limit=512)
             for offset in range(0, 5760, 512)]
    edges = [edge for page in pages for edge in page["connections"]]
    assert len(edges) == 5760
    assert [edge["source_index"] for edge in edges] == list(range(5760))
    assert all(page["has_more"] for page in pages[:-1]) and not pages[-1]["has_more"]
    assert pages[0]["bias"] == 0
    assert sum(edge["contribution"] for edge in edges) == pytest.approx(float(arrays["output"][0, 1]), rel=1e-6)


@pytest.mark.parametrize("index", [-1, True, 0.1, 2])
def test_invalid_scalar_indices_are_rejected(index):
    manifest, arrays = fixture()
    with pytest.raises(NeuronGraphError) as error:
        incoming_neuron(manifest, arrays, "output", index)
    assert error.value.status == 400


@pytest.mark.parametrize("kwargs", [{"offset": -1}, {"offset": 4}, {"limit": 0}, {"limit": 4097}, {"offset": True}])
def test_invalid_connection_page_bounds_are_rejected(kwargs):
    manifest, arrays = fixture()
    with pytest.raises(NeuronGraphError) as error:
        incoming_neuron(manifest, arrays, "output", 0, **kwargs)
    assert error.value.status == 400


def test_unknown_nodes_and_unweighted_operations_are_explicit():
    manifest, arrays = fixture()
    with pytest.raises(NeuronGraphError) as error:
        incoming_neuron(manifest, arrays, "missing", 0)
    assert error.value.status == 404
    result = incoming_neuron(manifest, arrays, "input", 1)
    assert result["supported"] is False and result["connections"] == []
    assert result["coordinates"] == [0, 1] and result["value"] == 2
    assert result["leaf"] and "Source input" in result["reason"]


def test_bad_saved_geometry_is_not_silently_mapped():
    manifest, arrays = fixture()
    broken = copy.deepcopy(manifest)
    broken["graph"]["nodes"][1]["attributes"]["in_features"] = 4
    with pytest.raises(NeuronGraphError, match="shapes") as error:
        incoming_neuron(broken, arrays, "output", 0)
    assert error.value.status == 503
    broken = copy.deepcopy(manifest)
    broken["graph"]["edges"] = []
    with pytest.raises(NeuronGraphError, match="exactly one"):
        incoming_neuron(broken, arrays, "output", 0)


def test_nonfinite_connection_values_are_null_not_invalid_json_numbers():
    manifest, arrays = fixture()
    arrays["input"][0, 0] = np.nan
    arrays["weight"][0, 1] = np.inf
    result = incoming_neuron(manifest, arrays, "output", 0)
    assert result["connections"][0]["value"] is None
    assert result["connections"][0]["contribution"] is None
    assert result["connections"][1]["weight"] is None
    assert result["connections"][1]["contribution"] is None


@pytest.mark.parametrize("configuration", [
    {"groups": 1, "stride": (1, 1), "padding": (1, 1), "dilation": (1, 1), "kernel": (3, 3)},
    {"groups": 2, "stride": (2, 1), "padding": (2, 1), "dilation": (2, 1), "kernel": (3, 2)},
    {"groups": 4, "stride": (1, 2), "padding": (0, 0), "dilation": (1, 2), "kernel": (2, 2)},
])
def test_conv_edges_reconstruct_actual_torch_outputs_with_groups_stride_padding_dilation(configuration):
    torch = pytest.importorskip("torch")
    generator = np.random.default_rng(42)
    groups = configuration["groups"]
    inputs = generator.normal(size=(1, 4, 7, 9)).astype(np.float32)
    weight = generator.normal(size=(8, 4 // groups, *configuration["kernel"])).astype(np.float32)
    bias = generator.normal(size=(8,)).astype(np.float32)
    output = torch.nn.functional.conv2d(torch.from_numpy(inputs), torch.from_numpy(weight), torch.from_numpy(bias),
                                      stride=configuration["stride"], padding=configuration["padding"],
                                      dilation=configuration["dilation"], groups=groups).numpy()
    attributes = {"in_channels": 4, "out_channels": 8, "groups": groups,
                  "kernel_size": list(configuration["kernel"]), "stride": list(configuration["stride"]),
                  "padding": list(configuration["padding"]), "dilation": list(configuration["dilation"]),
                  "padding_mode": "zeros"}
    manifest, arrays = fixture("Conv2d", inputs, weight, output, bias, attributes)
    # Boundary, interior, a later group, and final channel/position.
    positions = (0, int(output.size // 3), int(output.size // 2), output.size - 1)
    for index in positions:
        result = incoming_neuron(manifest, arrays, "output", index)
        assert result["total_connections"] == 4 // groups * math_product(configuration["kernel"])
        assert result["supported"] and not result["has_more"]
        reconstructed = result["bias"] + sum(edge["contribution"] for edge in result["connections"])
        assert reconstructed == pytest.approx(float(output.reshape(-1)[index]), rel=2e-5, abs=2e-5)
        output_channel = result["coordinates"][1]
        group_start = output_channel // (8 // groups) * (4 // groups)
        for edge in result["connections"]:
            if edge["padding"]:
                assert edge["source_index"] is None and edge["coordinates"] is None
                assert edge["value"] == edge["contribution"] == 0
            else:
                assert group_start <= edge["coordinates"][1] < group_start + 4 // groups
                assert edge["source_index"] == np.ravel_multi_index(edge["coordinates"], inputs.shape)
                assert edge["value"] == float(inputs[tuple(edge["coordinates"])])


def math_product(values):
    return values[0] * values[1]


def test_nonzero_conv_padding_mode_is_reported_unsupported():
    inputs = np.zeros((1, 1, 3, 3), dtype=np.float32)
    manifest, arrays = fixture("Conv2d", inputs=inputs, weight=np.zeros((1, 1, 3, 3), dtype=np.float32),
                               output=inputs.copy(), attributes={"padding_mode": "reflect"})
    result = incoming_neuron(manifest, arrays, "output", 0)
    assert not result["supported"] and "zero-padded" in result["reason"]


def operator_fixture(operation, inputs, output, *, attributes=None, extra_inputs=()):
    arrays = {"input": inputs, "output": output}
    parents = [{"id": "input", "op": "Input", "tensors": {"activation": "input"}}]
    for number, value in enumerate(extra_inputs):
        key = f"extra{number}"
        arrays[key] = value
        parents.append({"id": key, "op": "Input", "tensors": {"activation": key}})
    node = {"id": "output", "op": operation, "tensors": {"activation": "output"}, "attributes": attributes or {}}
    edges = [{"source": parent["id"], "target": "output", "kind": "residual" if operation == "Add" and index == 0 else "data"}
             for index, parent in enumerate(parents)]
    return {"snapshot_id": "a1", "graph": {"nodes": [*parents, node], "edges": edges}}, arrays


def assert_operator_reconstructs(manifest, arrays, indices=None):
    output = arrays["output"]
    for index in range(output.size) if indices is None else indices:
        result = incoming_neuron(manifest, arrays, "output", index)
        assert result["supported"]
        assert result["coefficient_kind"] == "operator_coefficient"
        assert all(edge["connection_kind"] == "operator_coefficient" for edge in result["connections"])
        assert result["bias"] == 0
        reconstructed = sum(edge["contribution"] for edge in result["connections"])
        assert reconstructed == pytest.approx(float(output.reshape(-1)[index]), rel=2e-5, abs=2e-5)
        for edge in result["connections"]:
            source = arrays[edge["source_node"]]
            assert edge["value"] == float(source.reshape(-1)[edge["source_index"]])
            assert edge["coordinates"] == list(np.unravel_index(edge["source_index"], source.shape))


def test_normalization_and_relu_trace_exact_source_scalars():
    pixels = np.array([[[[0, 1, 127, 255]]]], dtype=np.uint8)
    manifest, arrays = operator_fixture("Normalize", pixels, pixels.astype(np.float32) / 255)
    assert_operator_reconstructs(manifest, arrays)
    assert incoming_neuron(manifest, arrays, "output", 2)["connections"][0]["weight"] == 1 / 255
    inputs = np.array([[-2, 0, 3]], dtype=np.float32)
    manifest, arrays = operator_fixture("ReLU", inputs, np.maximum(inputs, 0))
    assert_operator_reconstructs(manifest, arrays)
    coefficients = [incoming_neuron(manifest, arrays, "output", i)["connections"][0]["weight"] for i in range(3)]
    assert coefficients == [0, 0, 1]
    assert "not a derivative" in incoming_neuron(manifest, arrays, "output", 0)["operator_semantics"]


def test_flatten_and_squeeze_keep_row_major_identity():
    inputs = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
    manifest, arrays = operator_fixture("Flatten", inputs, inputs.reshape(1, -1))
    assert_operator_reconstructs(manifest, arrays)
    result = incoming_neuron(manifest, arrays, "output", 19)
    assert result["connections"][0]["coordinates"] == [0, 1, 1, 3]
    inputs = np.array([[0.75]], dtype=np.float32)
    manifest, arrays = operator_fixture("Squeeze", inputs, inputs.squeeze(-1))
    assert_operator_reconstructs(manifest, arrays)


def test_residual_add_exposes_both_paths_and_pages_without_losing_identity():
    first = np.array([[[[1, 2], [3, 4]]]], dtype=np.float32)
    second = np.array([[[[5, 6], [7, 8]]]], dtype=np.float32)
    manifest, arrays = operator_fixture("Add", first, first + second, extra_inputs=(second,))
    assert_operator_reconstructs(manifest, arrays)
    first_page = incoming_neuron(manifest, arrays, "output", 2, limit=1)
    second_page = incoming_neuron(manifest, arrays, "output", 2, offset=1, limit=1)
    assert first_page["has_more"] and not second_page["has_more"]
    assert first_page["connections"][0]["source_node"] == "input"
    assert second_page["connections"][0]["source_node"] == "extra0"
    assert first_page["connections"][0]["source_index"] == second_page["connections"][0]["source_index"] == 2


def test_concat_trace_crosses_parent_boundaries_in_recorded_order():
    first = np.array([[1, 2]], dtype=np.float32)
    second = np.array([[3, 4, 5]], dtype=np.float32)
    third = np.array([[6]], dtype=np.float32)
    manifest, arrays = operator_fixture("Concat", first, np.concatenate((first, second, third), axis=-1), extra_inputs=(second, third))
    assert_operator_reconstructs(manifest, arrays)
    destinations = [(incoming_neuron(manifest, arrays, "output", index)["connections"][0]["source_node"],
                     incoming_neuron(manifest, arrays, "output", index)["connections"][0]["source_index"])
                    for index in range(6)]
    assert destinations == [("input", 0), ("input", 1), ("extra0", 0), ("extra0", 1), ("extra0", 2), ("extra1", 0)]


@pytest.mark.parametrize("input_shape,output_size", [((1, 2, 7, 9), (3, 4)), ((1, 1, 2, 2), (5, 4)), ((1, 2, 12, 16), (2, 4))])
def test_adaptive_average_pool_uses_exact_torch_bins(input_shape, output_size):
    torch = pytest.importorskip("torch")
    inputs = np.random.default_rng(91).normal(size=input_shape).astype(np.float32)
    output = torch.nn.functional.adaptive_avg_pool2d(torch.from_numpy(inputs), output_size).numpy()
    manifest, arrays = operator_fixture("AdaptiveAvgPool2d", inputs, output)
    assert_operator_reconstructs(manifest, arrays)


@pytest.mark.parametrize("attributes", [
    {"kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1], "dilation": [1, 1], "ceil_mode": False},
    {"kernel_size": [2, 2], "stride": [2, 2], "padding": [0, 0], "dilation": [1, 1], "ceil_mode": True},
    {"kernel_size": [3, 3], "stride": [2, 1], "padding": [1, 1], "dilation": [2, 1], "ceil_mode": False},
])
def test_max_pool_traces_valid_window_and_forward_winner_against_torch(attributes):
    torch = pytest.importorskip("torch")
    inputs = -np.arange(1, 71, dtype=np.float32).reshape(1, 2, 5, 7)
    output = torch.nn.functional.max_pool2d(torch.from_numpy(inputs), **attributes).numpy()
    manifest, arrays = operator_fixture("MaxPool2d", inputs, output, attributes=attributes)
    assert_operator_reconstructs(manifest, arrays)
    for index in (0, output.size - 1):
        result = incoming_neuron(manifest, arrays, "output", index)
        assert sum(edge["weight"] for edge in result["connections"]) == 1
        assert not any(edge["padding"] for edge in result["connections"])
        assert result["value"] < 0  # Padding must not introduce a zero winner.
        assert "not a derivative" in result["operator_semantics"]


def test_max_pool_ties_choose_first_valid_row_major_maximum():
    inputs = np.ones((1, 1, 3, 3), dtype=np.float32)
    attributes = {"kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1], "dilation": [1, 1], "ceil_mode": False}
    manifest, arrays = operator_fixture("MaxPool2d", inputs, inputs.copy(), attributes=attributes)
    result = incoming_neuron(manifest, arrays, "output", 0)
    assert result["total_connections"] == 4
    assert [edge["source_index"] for edge in result["connections"]] == [0, 1, 3, 4]
    assert [edge["weight"] for edge in result["connections"]] == [1, 0, 0, 0]


@pytest.mark.parametrize("operation", ["MaxPool2d", "ReLU"])
def test_nonfinite_forward_selection_is_explicitly_unsupported(operation):
    inputs = np.array([[[[np.nan, 1], [2, 3]]]], dtype=np.float32)
    attributes = {"kernel_size": [2, 2], "stride": [1, 1], "padding": [0, 0], "dilation": [1, 1], "ceil_mode": False}
    output = np.array([[[[np.nan]]]], dtype=np.float32) if operation == "MaxPool2d" else inputs.copy()
    manifest, arrays = operator_fixture(operation, inputs, output, attributes=attributes)
    result = incoming_neuron(manifest, arrays, "output", 0)
    assert not result["supported"] and "nonfinite" in result["reason"]


def test_bad_operator_geometry_or_missing_pool_attributes_are_not_guessed():
    inputs = np.zeros((1, 1, 3, 3), dtype=np.float32)
    manifest, arrays = operator_fixture("MaxPool2d", inputs, np.zeros((1, 1, 2, 2), dtype=np.float32))
    with pytest.raises(NeuronGraphError, match="kernel_size"):
        incoming_neuron(manifest, arrays, "output", 0)
    manifest, arrays = operator_fixture("Flatten", inputs, inputs.copy())
    with pytest.raises(NeuronGraphError, match="Flatten"):
        incoming_neuron(manifest, arrays, "output", 0)
    manifest, arrays = operator_fixture("Add", inputs, inputs, extra_inputs=(np.zeros((1, 1, 1, 1), dtype=np.float32),))
    with pytest.raises(NeuronGraphError, match="broadcasting"):
        incoming_neuron(manifest, arrays, "output", 0)


def test_every_operation_in_recorded_stock_model_is_traceable(tmp_path):
    torch = pytest.importorskip("torch")
    from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
    from dawn_rl.network_telemetry import NetworkRecorder

    model = HudImpalaActorCritic(HudPolicyConfig(
        image_height=16, image_width=32, depths=(4, 8, 8), embedding_dim=32,
        hidden_dim=16, hud_embedding_dim=8, fuel_height=8, fuel_width=32, rpm_height=16, rpm_width=16,
    ))
    observations = {name: torch.full((1, *shape), 100, dtype=torch.uint8)
                    for name, shape in model.config.observation_shapes.items()}
    manifest = NetworkRecorder(model, tmp_path).capture(observations)
    with np.load(tmp_path / manifest["arrays_file"], allow_pickle=False) as arrays:
        for node in manifest["graph"]["nodes"]:
            for index in sorted({0, node["activation_count"] // 2, node["activation_count"] - 1}):
                result = incoming_neuron(manifest, arrays, node["id"], index, limit=4096)
                if node["op"] == "Input":
                    assert result["leaf"] and result["total_connections"] == 0
                    continue
                assert result["supported"], (node["id"], result.get("reason"))
                assert not result["has_more"]
                reconstructed = result["bias"] + sum(edge["contribution"] for edge in result["connections"])
                assert reconstructed == pytest.approx(result["value"], rel=2e-5, abs=2e-5), node["id"]
