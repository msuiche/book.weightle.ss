#!/usr/bin/env python3
"""Inspect one synthetic GLP v1 record in memory. Not a general GLP reader."""

from dataclasses import dataclass
from hashlib import sha256
from math import isclose, isfinite
from struct import calcsize, pack, unpack


UINT32, FLOAT32, STRING = 4, 6, 8  # GGUF metadata tags
F32 = 0  # ggml_type, not a metadata tag
HOOK = "residual_stream_post_layer"
TOY_BASE = ("toy-style", "0" * 39 + "1")


def string(value):
    raw = value.encode("utf-8")
    return pack("<Q", len(raw)) + raw


def padded(raw, alignment):
    return raw + b"\0" * (-len(raw) % alignment)


def fixture(*, layers="3", created="2026-12-01"):
    payload = pack("<2f", 1.0, 0.0)
    metadata = (
        ("general.architecture", STRING, "controlvector"),
        ("general.alignment", UINT32, 32),
        ("general.base_model.count", UINT32, 1),
        ("general.base_model.0.name", STRING, TOY_BASE[0]),
        ("general.base_model.0.version", STRING, TOY_BASE[1]),
        ("glp.spec_version", UINT32, 1),
        ("glp.mode", STRING, "project"),
        ("glp.hook_point", STRING, HOOK),
        ("glp.alpha_default", FLOAT32, 0.5),
        ("glp.layer_ids_zero_based", STRING, layers),
        ("glp.content_sha256", STRING, sha256(payload).hexdigest()),
        ("glp.created", STRING, created),
    )
    directory = bytearray(b"GGUF" + pack("<IQQ", 3, 1, len(metadata)))
    for key, tag, value in metadata:
        directory += string(key) + pack("<I", tag)
        directory += (string(value) if tag == STRING else
                      pack("<I" if tag == UINT32 else "<f", value))
    directory += string("direction.3") + pack("<IQIQ", 1, 2, F32, 0)
    return padded(directory, 32) + padded(payload, 32)


@dataclass(frozen=True)
class TensorRecord:
    name: str
    width: int
    offset: int
    start: int
    payload: memoryview


def inspect(raw):
    """Read the wire tags and one F32 descriptor without interpreting GLP."""
    data = memoryview(raw)
    pos = 0

    def take(size):
        nonlocal pos
        end = pos + size
        if end > len(data):
            raise ValueError("GGUF: truncated record")
        span = data[pos:end]
        pos = end
        return span

    def read(fmt):
        return unpack(fmt, take(calcsize(fmt)))

    def read_string():
        (size,) = read("<Q")
        return bytes(take(size)).decode("utf-8")

    if take(4) != b"GGUF":
        raise ValueError("GGUF: bad magic")
    version, tensor_count, metadata_count = read("<IQQ")
    if (version, tensor_count) != (3, 1):
        raise ValueError("exercise expects GGUF v3 with one tensor")
    metadata = {}
    for _ in range(metadata_count):
        key = read_string()
        (tag,) = read("<I")
        if key in metadata or tag not in (UINT32, FLOAT32, STRING):
            raise ValueError("GGUF: duplicate key or unsupported toy metadata tag")
        value = read_string() if tag == STRING else read("<I" if tag == UINT32 else "<f")[0]
        metadata[key] = (tag, value)
    name = read_string()
    (rank,) = read("<I")
    if rank != 1:
        raise ValueError("exercise expects a one-dimensional descriptor")
    width, dtype, offset = read("<QIQ")
    tag, alignment = metadata["general.alignment"]
    if tag != UINT32 or alignment < 8 or alignment & (alignment - 1):
        raise ValueError("GGUF: invalid alignment")
    if dtype != F32 or width == 0 or offset % alignment:
        raise ValueError("GGUF: invalid F32 descriptor")
    start = pos + (-pos % alignment) + offset
    end = start + 4 * width
    if end > len(data):
        raise ValueError("GGUF: F32 span outside the file")
    return metadata, TensorRecord(name, width, offset, start, data[start:end]), pos


@dataclass(frozen=True)
class ApplyPlan:
    base_pin: tuple[str, str]
    content_id: str
    hook: str
    layer: int
    direction: tuple[float, ...]
    strength: float


def resolve(metadata, tensor, *, loaded_base, width, depth, override=None):
    def get(key, tag):
        stored_tag, value = metadata[key]
        if stored_tag != tag:
            raise ValueError(f"GLP: wrong metadata type for {key}")
        return value

    version = get("glp.spec_version", UINT32)
    mode = get("glp.mode", STRING)
    hook = get("glp.hook_point", STRING)
    if (version, mode, hook) != (1, "project", HOOK):
        raise ValueError("exercise implements only GLP v1 post-layer project")
    prefix, _, suffix = tensor.name.partition(".")
    if prefix != "direction" or not suffix.isascii() or not suffix.isdecimal():
        raise ValueError("GLP: invalid rank-one tensor name")
    layer = int(suffix)
    if suffix != str(layer) or get("glp.layer_ids_zero_based", STRING) != suffix:
        raise ValueError("GLP: declared layers disagree with direction names")
    content_id = sha256(tensor.payload).hexdigest()
    if content_id != get("glp.content_sha256", STRING):
        raise ValueError("GLP: payload identity mismatch")
    direction = unpack(f"<{tensor.width}f", tensor.payload)
    if not isclose(sum(x * x for x in direction), 1.0, rel_tol=1e-6):
        raise ValueError("GLP: fixture must carry a finite unit row")
    base_pin = (get("general.base_model.0.name", STRING),
                get("general.base_model.0.version", STRING))
    if get("general.base_model.count", UINT32) != 1 or base_pin != loaded_base:
        raise ValueError("bind: checkpoint mismatch")
    if not 0 <= layer < depth or tensor.width != width:
        raise ValueError("bind: layer or width mismatch")
    default = get("glp.alpha_default", FLOAT32)
    strength = default if override is None else override
    if not isfinite(default) or not isfinite(strength):
        raise ValueError("bind: non-finite strength")
    if strength == 0.0:
        return None  # stock route: no edit plan installed
    return ApplyPlan(base_pin, content_id, hook, layer, direction, strength)


def next_consumer(layer, h, plan):
    """Use the forwarded tuple, not the stored direction, as the next input."""
    if plan is not None and layer == plan.layer:
        read = sum(x * d for x, d in zip(h, plan.direction))
        h = tuple(x - plan.strength * read * d for x, d in zip(h, plan.direction))
    return h, h[0] + 2 * h[1]  # synthetic downstream read, not logits


def main():
    raw = fixture()
    metadata, tensor, descriptor_end = inspect(raw)
    assert (descriptor_end, tensor.offset, tensor.start, tensor.width) == (683, 0, 704, 2)
    assert tensor.payload.hex(" ") == "00 00 80 3f 00 00 00 00"
    print(f"descriptor ends at {descriptor_end}: {tensor.name}, F32[{tensor.width}], offset {tensor.offset}")
    print(f"payload [{tensor.start}, {tensor.start + len(tensor.payload)}): {tensor.payload.hex(' ')}")

    model = {"loaded_base": TOY_BASE, "width": 2, "depth": 5}
    plan = resolve(metadata, tensor, **model)
    print(f"content SHA-256: {plan.content_id}")
    print(f"bound {plan.hook}, L{plan.layer}.0, d={plan.direction}, alpha={plan.strength}")
    h = (2.0, 3.0)
    stock = next_consumer(3, h, None)
    assert stock == ((2.0, 3.0), 8.0)
    assert next_consumer(2, h, plan) == stock
    edited = next_consumer(3, h, plan)
    assert edited == ((1.0, 3.0), 7.0)
    print(f"L4 input and toy read: {edited} (stock: {stock})")
    overridden = resolve(metadata, tensor, **model, override=1.0)
    stronger = next_consumer(3, h, overridden)
    assert stronger == ((0.0, 3.0), 6.0)
    print(f"request alpha 1.0: {stronger}")
    off = resolve(metadata, tensor, **model, override=0.0)
    assert off is None and next_consumer(3, h, off) == stock
    print(f"request alpha 0.0: no edit plan, stock {stock}")

    repackaged = fixture(created="2026-12-02")
    other_meta, other_tensor, _ = inspect(repackaged)
    assert sha256(raw).digest() != sha256(repackaged).digest()
    assert resolve(other_meta, other_tensor, **model) == plan
    print("repackaged: different file digest, same resolved plan")

    bad_meta, same_tensor, _ = inspect(fixture(layers="2"))
    assert same_tensor == tensor
    try:
        resolve(bad_meta, same_tensor, **model)
    except ValueError as exc:
        assert str(exc) == "GLP: declared layers disagree with direction names"
        print(f"same F32 span, rejected: {exc}")
    else:
        raise AssertionError("accepted conflicting coverage metadata")


if __name__ == "__main__":
    main()
