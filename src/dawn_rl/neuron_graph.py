"""Incoming scalar connections through the stock HUD policy's complete graph.

Connections describe the stored computation, not causal importance. Products
are evaluated as Python floats for inspection; a reconstructed sum may differ
slightly from the backend's float32 accumulation. Tensor indices are row-major
and include the snapshot's singleton batch dimension.

Learned weights and effective operator coefficients are labelled separately.
ReLU and maximum-pool coefficients describe the recorded forward selection,
not gradients, derivatives, or causal importance.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np


class NeuronGraphError(ValueError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _integer(value, name, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise NeuronGraphError(400, f"{name} must be an integer >= {minimum}")
    return value


def _attribute(value, name, *, minimum=1):
    if type(value) is not int or value < minimum:
        raise NeuronGraphError(503, f"Invalid saved {name} attribute")
    return value


def _pair(value, name, *, minimum=1):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise NeuronGraphError(503, f"Invalid saved {name} attribute")
    return tuple(_attribute(item, name, minimum=minimum) for item in value)


def _number(value):
    number = float(value)
    return number if math.isfinite(number) else None


def _tensor(arrays: Mapping, node: dict, kind: str, *, optional=False):
    key = node.get("tensors", {}).get(kind)
    if key is None and optional:
        return None
    if not isinstance(key, str):
        raise NeuronGraphError(503, f"Saved node lacks its {kind} tensor")
    try:
        tensor = arrays[key]
    except KeyError:
        raise NeuronGraphError(503, "Saved connection references an unavailable tensor") from None
    if not isinstance(tensor, np.ndarray) or tensor.dtype.kind not in "biuf":
        raise NeuronGraphError(503, "Saved connection tensor is not numeric")
    return tensor


def _operator_neuron(result, manifest, arrays, nodes, node, output, index, offset, limit):
    """Map each nonweighted stock operation, retaining exact parent indices."""
    operation = node.get("op")
    incoming = [edge for edge in manifest["graph"]["edges"] if edge["target"] == node["id"]]
    result["coefficient_kind"] = "operator_coefficient"
    if operation == "Input":
        if incoming:
            raise NeuronGraphError(503, "A saved Input node cannot have incoming graph edges")
        if offset:
            raise NeuronGraphError(400, "offset exceeds the incoming connection count")
        result.update({"leaf": True, "coefficient_kind": "input_leaf",
                       "reason": "Source input: this scalar enters the model and has no incoming network connections"})
        return result
    supported = {"Normalize", "ReLU", "Flatten", "Squeeze", "Add", "Concat", "AdaptiveAvgPool2d", "MaxPool2d"}
    if operation not in supported:
        result["reason"] = "Incoming scalar connections are not mapped for this operation type"
        return result
    expected_parents = 2 if operation == "Add" else None if operation == "Concat" else 1
    if (not incoming or (expected_parents is not None and len(incoming) != expected_parents)
            or any(edge["source"] not in nodes for edge in incoming)):
        raise NeuronGraphError(503, "Saved operation has inconsistent parent connections")
    if operation != "Add" and any(edge["kind"] != "data" for edge in incoming):
        raise NeuronGraphError(503, "Saved operation has an unsupported non-data parent")
    parents = [(edge["source"], _tensor(arrays, nodes[edge["source"]], "activation")) for edge in incoming]
    parent_id, inputs = parents[0]
    attributes = node.get("attributes", {})
    if not isinstance(attributes, dict):
        raise NeuronGraphError(503, "Saved operation attributes are invalid")

    # connection(position) returns (parent ID, parent array, flat parent index,
    # effective forward coefficient); no large list of connections is built.
    if operation in {"Normalize", "ReLU"}:
        if inputs.shape != output.shape:
            raise NeuronGraphError(503, "Saved elementwise operation changed tensor shape")
        if operation == "Normalize":
            if inputs.dtype != np.uint8 or output.dtype.kind != "f" or attributes.get("divisor", 255) != 255:
                raise NeuronGraphError(503, "Normalize requires the stock uint8-to-float division by 255")
            coefficient = 1.0 / 255.0
            semantics = "Source pixel divided by 255; a fixed normalization coefficient"
        else:
            value = float(inputs.reshape(-1)[index])
            if not math.isfinite(value):
                result["reason"] = "Cannot assign a finite ReLU forward gate to a nonfinite saved input"
                return result
            coefficient = 1.0 if value > 0 else 0.0
            semantics = "ReLU forward gate: retain positive values, otherwise output zero; not a derivative"
        total = 1

        def connection(position):
            return parent_id, inputs, index, coefficient

    elif operation in {"Flatten", "Squeeze"}:
        if inputs.size != output.size:
            raise NeuronGraphError(503, "Saved reshape operation changed the number of scalar values")
        if operation == "Flatten":
            if (inputs.ndim < 2 or output.shape != (inputs.shape[0], math.prod(inputs.shape[1:]))
                    or attributes.get("start_dim", 1) != 1 or attributes.get("end_dim", -1) != -1):
                raise NeuronGraphError(503, "Only stock batch-preserving Flatten geometry is supported")
        elif not inputs.ndim or inputs.shape[-1] != 1 or output.shape != inputs.shape[:-1]:
            raise NeuronGraphError(503, "Only stock trailing-singleton Squeeze geometry is supported")
        total = 1
        semantics = "Row-major identity mapping; the scalar is unchanged by reshaping"

        def connection(position):
            return parent_id, inputs, index, 1.0

    elif operation == "Add":
        if any(parent.shape != output.shape for _, parent in parents):
            raise NeuronGraphError(503, "Saved residual addition requires equal shapes without broadcasting")
        total = 2
        semantics = "Residual addition: sum the two saved parent scalars with fixed coefficients of one"

        def connection(position):
            source, parent = parents[position]
            return source, parent, index, 1.0

    elif operation == "Concat":
        if (output.ndim != 2 or output.shape[0] != 1 or attributes.get("dim", -1) not in {-1, 1}
                or any(parent.ndim != 2 or parent.shape[0] != 1 for _, parent in parents)
                or sum(parent.shape[1] for _, parent in parents) != output.shape[1]):
            raise NeuronGraphError(503, "Saved Concat requires ordered single-batch feature vectors")
        remaining = index
        for source, parent in parents:
            if remaining < parent.shape[1]:
                selected_parent, selected_input, selected_index = source, parent, remaining
                break
            remaining -= parent.shape[1]
        total = 1
        semantics = "Concatenation routes this scalar from its ordered parent feature vector"

        def connection(position):
            return selected_parent, selected_input, selected_index, 1.0

    else:
        if (inputs.ndim != 4 or output.ndim != 4 or inputs.shape[:2] != output.shape[:2]
                or inputs.shape[0] != 1 or any(size <= 0 for size in (*inputs.shape, *output.shape))):
            raise NeuronGraphError(503, "Saved pooling requires matching single-batch NCHW channel geometry")
        batch, channel, output_y, output_x = result["coordinates"]
        if operation == "AdaptiveAvgPool2d":
            y_start = output_y * inputs.shape[2] // output.shape[2]
            y_end = ((output_y + 1) * inputs.shape[2] + output.shape[2] - 1) // output.shape[2]
            x_start = output_x * inputs.shape[3] // output.shape[3]
            x_end = ((output_x + 1) * inputs.shape[3] + output.shape[3] - 1) // output.shape[3]
            rows, columns = range(y_start, y_end), range(x_start, x_end)
            total = len(rows) * len(columns)
            coefficient = 1.0 / total
            semantics = "Adaptive average pooling: exact floor/ceil bin, each scalar weighted by one divided by bin size"

            def coefficient_at(position):
                return coefficient

        else:
            kernel = _pair(attributes.get("kernel_size"), "kernel_size")
            stride = _pair(attributes.get("stride"), "stride")
            padding = _pair(attributes.get("padding"), "padding", minimum=0)
            dilation = _pair(attributes.get("dilation"), "dilation")
            ceil_mode = attributes.get("ceil_mode")
            if type(ceil_mode) is not bool or any(padding[axis] > kernel[axis] // 2 for axis in range(2)):
                raise NeuronGraphError(503, "Saved MaxPool2d padding or ceil_mode is unsupported")
            expected = []
            for axis in range(2):
                numerator = inputs.shape[axis + 2] + 2 * padding[axis] - dilation[axis] * (kernel[axis] - 1) - 1
                size = (numerator + (stride[axis] - 1 if ceil_mode else 0)) // stride[axis] + 1
                if ceil_mode and (size - 1) * stride[axis] >= inputs.shape[axis + 2] + padding[axis]:
                    size -= 1
                expected.append(size)
            if output.shape[2:] != tuple(expected):
                raise NeuronGraphError(503, "Saved MaxPool2d output geometry is inconsistent")
            valid_axes = []
            for axis, output_position in enumerate((output_y, output_x)):
                start = output_position * stride[axis] - padding[axis]
                first_kernel = max(0, (-start + dilation[axis] - 1) // dilation[axis])
                last_kernel = min(kernel[axis], (inputs.shape[axis + 2] - 1 - start) // dilation[axis] + 1)
                valid_axes.append(range(start + first_kernel * dilation[axis],
                                        start + last_kernel * dilation[axis], dilation[axis]))
            rows, columns = valid_axes
            total = len(rows) * len(columns)
            if not total:
                raise NeuronGraphError(503, "Saved MaxPool2d window contains no real source scalars")
            window = inputs[batch, channel, rows.start:rows.stop:rows.step, columns.start:columns.stop:columns.step]
            if not np.isfinite(window).all():
                result["reason"] = "Cannot select a reliable finite MaxPool2d winner from nonfinite saved inputs"
                return result
            winner = int(np.argmax(window))  # First row-major maximum, including ties.
            semantics = "Max pooling forward selection: first maximum gets coefficient one, other valid cells zero; padded cells omitted; not a derivative"

            def coefficient_at(position):
                return 1.0 if position == winner else 0.0

        def connection(position):
            row, column = divmod(position, len(columns))
            source_index = int(np.ravel_multi_index((batch, channel, rows[row], columns[column]), inputs.shape))
            return parent_id, inputs, source_index, coefficient_at(position)

    if offset > total:
        raise NeuronGraphError(400, "offset exceeds the incoming connection count")
    connections = []
    for position in range(offset, min(offset + limit, total)):
        source, parent, source_index, coefficient = connection(position)
        value = float(parent.reshape(-1)[source_index])
        connections.append({
            "source_node": source, "source_index": source_index,
            "coordinates": [int(value) for value in np.unravel_index(source_index, parent.shape)],
            "value": _number(value), "weight": _number(coefficient),
            "contribution": _number(value * coefficient), "padding": False,
            "connection_kind": "operator_coefficient",
        })
    result.update({"supported": True, "bias": 0.0, "total_connections": total,
                   "returned": len(connections), "has_more": offset + len(connections) < total,
                   "connections": connections, "operator_semantics": semantics,
                   "contribution_semantics": "stored input value × fixed or forward-selected operator coefficient; not learned weights or causal attribution"})
    return result


def incoming_neuron(manifest: dict, arrays: Mapping, node_id: str, index: int,
                    *, offset: int = 0, limit: int = 512) -> dict:
    """Return a bounded page of every incoming connection to a selected scalar."""
    _integer(index, "index")
    _integer(offset, "offset")
    _integer(limit, "limit", minimum=1)
    if limit > 4096:
        raise NeuronGraphError(400, "limit must not exceed 4096")
    nodes = {node["id"]: node for node in manifest["graph"]["nodes"]}
    node = nodes.get(node_id)
    if node is None:
        raise NeuronGraphError(404, "Network node is not present in this snapshot")
    output = _tensor(arrays, node, "activation")
    if index >= output.size:
        raise NeuronGraphError(400, "index exceeds the activation size")
    coordinates = [int(value) for value in np.unravel_index(index, output.shape)]
    result = {
        "snapshot_id": manifest["snapshot_id"], "node": node_id, "index": index,
        "coordinates": coordinates, "value": _number(output.reshape(-1)[index]),
        "bias": None, "total_connections": 0, "offset": offset,
        "returned": 0, "has_more": False, "connections": [], "supported": False,
    }
    if node.get("op") not in {"Linear", "Conv2d"}:
        return _operator_neuron(result, manifest, arrays, nodes, node, output, index, offset, limit)
    parents = [edge["source"] for edge in manifest["graph"]["edges"]
               if edge["target"] == node_id and edge["kind"] == "data"]
    if len(parents) != 1 or parents[0] not in nodes:
        raise NeuronGraphError(503, "Saved weighted operation must have exactly one data parent")
    parent_id = parents[0]
    inputs = _tensor(arrays, nodes[parent_id], "activation")
    weight = _tensor(arrays, node, "weight")
    bias = _tensor(arrays, node, "bias", optional=True)
    attributes = node.get("attributes", {})
    if not isinstance(attributes, dict):
        raise NeuronGraphError(503, "Saved operation attributes are invalid")

    if node["op"] == "Linear":
        input_features = _attribute(attributes.get("in_features"), "in_features")
        output_features = _attribute(attributes.get("out_features"), "out_features")
        if (inputs.shape != (1, input_features) or output.shape != (1, output_features)
                or weight.shape != (output_features, input_features)):
            raise NeuronGraphError(503, "Saved Linear tensor shapes disagree with its attributes")
        output_channel = coordinates[1]
        total = input_features

        def connection(position):
            return [0, position], float(inputs[0, position]), float(weight[output_channel, position]), False

    else:
        if attributes.get("padding_mode", "zeros") != "zeros":
            result["reason"] = "Only zero-padded Conv2d connection mapping is currently supported"
            return result
        in_channels = _attribute(attributes.get("in_channels"), "in_channels")
        out_channels = _attribute(attributes.get("out_channels"), "out_channels")
        groups = _attribute(attributes.get("groups"), "groups")
        kernel = _pair(attributes.get("kernel_size"), "kernel_size")
        stride = _pair(attributes.get("stride"), "stride")
        padding = _pair(attributes.get("padding"), "padding", minimum=0)
        dilation = _pair(attributes.get("dilation"), "dilation")
        if in_channels % groups or out_channels % groups:
            raise NeuronGraphError(503, "Saved Conv2d groups do not divide its channels")
        channels_per_group = in_channels // groups
        if (inputs.ndim != 4 or inputs.shape[:2] != (1, in_channels)
                or output.ndim != 4 or output.shape[:2] != (1, out_channels)
                or weight.shape != (out_channels, channels_per_group, *kernel)):
            raise NeuronGraphError(503, "Saved Conv2d tensor shapes disagree with its attributes")
        expected_spatial = tuple((inputs.shape[axis + 2] + 2 * padding[axis]
                                  - dilation[axis] * (kernel[axis] - 1) - 1) // stride[axis] + 1
                                 for axis in range(2))
        if output.shape[2:] != expected_spatial:
            raise NeuronGraphError(503, "Saved Conv2d output geometry is inconsistent")
        _, output_channel, output_y, output_x = coordinates
        input_channel_start = (output_channel // (out_channels // groups)) * channels_per_group
        total = channels_per_group * kernel[0] * kernel[1]

        def connection(position):
            local_channel, spatial = divmod(position, kernel[0] * kernel[1])
            kernel_y, kernel_x = divmod(spatial, kernel[1])
            channel = input_channel_start + local_channel
            y = output_y * stride[0] - padding[0] + kernel_y * dilation[0]
            x = output_x * stride[1] - padding[1] + kernel_x * dilation[1]
            outside = not (0 <= y < inputs.shape[2] and 0 <= x < inputs.shape[3])
            source_coordinates = None if outside else [0, channel, y, x]
            value = 0.0 if outside else float(inputs[0, channel, y, x])
            return source_coordinates, value, float(weight[output_channel, local_channel, kernel_y, kernel_x]), outside

    if bias is not None and bias.shape != (output.shape[1],):
        raise NeuronGraphError(503, "Saved bias shape disagrees with the output channels")
    if offset > total:
        raise NeuronGraphError(400, "offset exceeds the incoming connection count")
    connections = []
    for position in range(offset, min(offset + limit, total)):
        source_coordinates, value, coefficient, is_padding = connection(position)
        source_index = None if is_padding else int(np.ravel_multi_index(tuple(source_coordinates), inputs.shape))
        connections.append({
            "source_node": parent_id, "source_index": source_index,
            "coordinates": source_coordinates, "value": _number(value),
            "weight": _number(coefficient), "contribution": _number(value * coefficient),
            "padding": is_padding, "connection_kind": "learned_weight",
        })
    result.update({
        "supported": True, "bias": 0.0 if bias is None else _number(bias[output_channel]),
        "coefficient_kind": "learned_weight",
        "total_connections": total, "returned": len(connections),
        "has_more": offset + len(connections) < total, "connections": connections,
        "contribution_semantics": "stored input value × weight; not causal attribution",
    })
    return result


__all__ = ["NeuronGraphError", "incoming_neuron"]
