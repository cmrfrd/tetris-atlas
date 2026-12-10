#!/usr/bin/env python3
"""Check the fixed native MLP against an independent scalar implementation."""

import math
from pathlib import Path
import struct
import sys


SHAPES = ((214, 64), (64, 64), (64, 64), (64, 1), (64, 64))
FIXTURES = (
    ((0,) * 10, 0, 126, 0.25),
    ((3, 3) + (0,) * 8, 1, 124, 0.5),
    ((1, 0, 4, 0, 16, 0, 64, 0, 256, 524288), 6, 0, 0.75),
)


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def parameters():
    seed = 19
    layers = []
    for width, height in SHAPES:
        layer = []
        for _ in range(height):
            row = []
            for col in range(width + 1):
                seed = (1664525 * seed + 1013904223) & 0xFFFF_FFFF
                value = f32(((seed >> 8) / 2**24 - 0.5) * f32(0.1))
                row.append(0.0 if col == width else value)
            layer.append(row)
        layers.append(layer)
    return layers


def inputs(board, current, remaining):
    return (
        [float((column >> row) & 1) for column in board for row in range(20)]
        + [float(piece == current) for piece in range(7)]
        + [float((remaining >> piece) & 1) for piece in range(7)]
    )


def affine(layer, vector):
    return [math.fsum(w * x for w, x in zip(row[:-1], vector, strict=True)) + row[-1]
            for row in layer]


def sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def forward(layers, vector):
    first = [max(0.0, value) for value in affine(layers[0], vector)]
    value = affine(layers[1], first)
    gate = affine(layers[4], first)
    product = [x * (g * sigmoid(g)) for x, g in zip(value, gate, strict=True)]
    residual = [x + y for x, y in zip(first, affine(layers[2], product), strict=True)]
    return affine(layers[3], residual)[0], [vector, first, value, residual, gate, product]


def loss(logit, target):
    return max(0.0, logit) - logit * target + math.log1p(math.exp(-abs(logit)))


def affine_gradient(layer, inputs, delta):
    weights = [[*(d * x for x in inputs), d] for d in delta]
    upstream = [sum(row[i] * d for row, d in zip(layer, delta, strict=True))
                for i in range(len(inputs))]
    return weights, upstream


def backward(layers, values, logit, target):
    vector, first, value, residual, gate, product = values
    g3, skip = affine_gradient(layers[3], residual, [sigmoid(logit) - target])
    g2, downstream = affine_gradient(layers[2], product, skip)
    gate_delta = []
    value_delta = []
    for g, u, upstream in zip(gate, value, downstream, strict=True):
        p = sigmoid(g)
        swish = g * p
        value_delta.append(upstream * swish)
        gate_delta.append(upstream * u * (p + swish * (1 - p)))
    g4, from_gate = affine_gradient(layers[4], first, gate_delta)
    g1, from_value = affine_gradient(layers[1], first, value_delta)
    projected = [((r + g) + u) if x > 0.0 else 0.0
                 for r, g, u, x in zip(skip, from_gate, from_value, first, strict=True)]
    g0, _ = affine_gradient(layers[0], vector, projected)
    return [g0, g1, g2, g3, g4]


def cells(layers):
    for layer in layers:
        for row in layer:
            for col in range(len(row)):
                yield row, col


def flatten(layers):
    return [row[col] for row, col in cells(layers)]


def batch(layers):
    gradient = [0.0] * len(flatten(layers))
    total_loss = 0.0
    for board, current, remaining, target in FIXTURES:
        logit, values = forward(layers, inputs(board, current, remaining))
        total_loss += loss(logit, target)
        for i, value in enumerate(flatten(backward(layers, values, logit, target))):
            gradient[i] += value
    return total_loss, gradient


def verify(label, expected, observed, tolerance):
    error = 0.0
    for i, (a, b) in enumerate(zip(expected, observed, strict=True)):
        assert math.isfinite(b) and abs(a - b) <= tolerance, (label, i, a, b)
        error = max(error, abs(a - b))
    print(f"{label} max absolute error {error:.3g}")


def finite_differences(weights, gradient):
    cursor = 0
    for layer in weights:
        local = list(cells([layer]))
        slot = max(range(len(local)), key=lambda i: abs(gradient[cursor + i]))
        row, col = local[slot]
        original = row[col]
        eps = 1e-5
        row[col] = original + eps
        plus = batch(weights)[0]
        row[col] = original - eps
        minus = batch(weights)[0]
        row[col] = original
        numerical = (plus - minus)/ (2 * eps)
        assert math.isclose(numerical, gradient[cursor + slot], abs_tol=1e-7)
        cursor += len(local)
    print("finite differences matched one active parameter in every layer")


def check(parity_path, overfit_path):
    source = iter(parity_path.read_text().splitlines())
    weights = parameters()
    for index, (board, current, remaining, _) in enumerate(FIXTURES):
        assert next(source) == "forward"
        logit, values = forward(weights, inputs(board, current, remaining))
        verify(f"logit {index}", [logit], [float(next(source))], 2e-6)
        for layer_id, layer in enumerate(values):
            verify(f"activations {index}/{layer_id}", layer,
                   [float(next(source)) for _ in layer], 0.0 if layer_id == 0 else 2e-6)

    _, gradient = batch(weights)
    finite_differences(weights, gradient)
    assert next(source) == "gradient"
    verify("summed gradient", gradient, [float(next(source)) for _ in gradient], 2e-6)
    first = [0.0] * len(gradient)
    second = first.copy()
    first_step = []
    for step in (1, 2):
        total_loss, gradient = batch(weights)
        assert next(source) == f"adam{step}"
        observed_loss = float(next(source))
        verify(f"batch {step} loss", [total_loss / len(FIXTURES)], [observed_loss], 2e-6)
        if step == 1:
            first_step.append(observed_loss)
        for i, (row, col) in enumerate(cells(weights)):
            g = gradient[i] / len(FIXTURES)
            first[i] = 0.9 * first[i] + 0.1 * g
            second[i] = 0.999 * second[i] + 0.001 * g * g
            mean = first[i] / (1.0 - 0.9**step)
            variance = second[i] / (1.0 - 0.999**step)
            row[col] -= 0.001 * mean / (math.sqrt(variance) + 1e-8)
        for label, values, tolerance in [("weights", flatten(weights), 3e-5),
                                         ("first moment", first, 2e-6),
                                         ("second moment", second, 2e-8)]:
            observed = [float(next(source)) for _ in values]
            verify(f"adam {step} {label}", values, observed, tolerance)
            if step == 1:
                first_step.extend(observed)
    assert next(source) == "split1"
    verify("uneven microbatches and an empty microbatch", first_step,
           [float(next(source)) for _ in first_step], 0.0)
    assert next(source, None) is None

    losses = [float(line) for line in overfit_path.read_text().splitlines()]
    entropy = sum(-y * math.log(y) - (1 - y) * math.log(1 - y) for *_, y in FIXTURES) / len(FIXTURES)
    assert len(losses) == 60 and all(map(math.isfinite, losses))
    assert entropy - 2e-6 <= losses[-1] < min(losses[0] - 0.02, entropy + 0.002)
    print(f"fixed-batch fit {losses[0]:.6f} -> {losses[-1]:.6f}, minimum {entropy:.6f}")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
