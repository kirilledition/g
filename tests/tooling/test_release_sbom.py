"""Normalize only local component identifiers and their CycloneDX 1.5 graph references."""

import json
import typing

import pytest

import tooling.release.cyclonedx as cyclonedx

REGISTRY = "registry+https://github.com/rust-lang/crates.io-index#libc@0.2.186"


class Graph(typing.TypedDict):
    metadata: dict[str, object]
    components: list[dict[str, object]]
    dependencies: list[dict[str, object]]


def graph(workspace: str, target: str, engine: str) -> Graph:
    return {
        "metadata": {
            "tools": [{"vendor": "CycloneDX", "name": "cargo-cyclonedx", "version": "0.5.9"}],
            "component": {
                "type": "library",
                "name": "g",
                "version": "0.1.0",
                "bom-ref": workspace,
                "purl": "pkg:cargo/g@0.1.0?download_url=file://.",
                "components": [
                    {
                        "type": "library",
                        "name": "_core",
                        "version": "0.1.0",
                        "bom-ref": target,
                        "purl": "pkg:cargo/g@0.1.0?download_url=file://.#src/lib.rs",
                    }
                ],
            },
        },
        "components": [
            {
                "type": "library",
                "name": "g-engine",
                "version": "0.1.0",
                "bom-ref": engine,
                "purl": "pkg:cargo/g-engine@0.1.0?download_url=file://crates/engine",
            },
            {
                "type": "library",
                "name": "libc",
                "version": "0.2.186",
                "bom-ref": REGISTRY,
                "purl": "pkg:cargo/libc@0.2.186",
                "description": "Raw FFI bindings to platform libraries like libc.",
                "licenses": [{"expression": "MIT OR Apache-2.0"}],
                "hashes": [{"alg": "SHA-256", "content": "ab" * 32}],
                "externalReferences": [{"type": "vcs", "url": "https://github.com/rust-lang/libc"}],
            },
        ],
        "dependencies": [
            {"ref": workspace, "dependsOn": [engine, REGISTRY]},
            {"ref": target, "dependsOn": [workspace]},
            {"ref": engine, "dependsOn": [REGISTRY]},
            {"ref": REGISTRY},
        ],
    }


def local_graph(directory: str = "/tmp/build/source") -> Graph:
    workspace = f"path+file://{directory}#g@0.1.0"
    return graph(workspace, f"{workspace} bin-target-0", f"path+file://{directory}/crates/engine#g-engine@0.1.0")


def encode(inventory: Graph, *, version: str = "1.5") -> bytes:
    return json.dumps({"bomFormat": "CycloneDX", "specVersion": version, "version": 1, **inventory}).encode()


def test_same_graph_across_build_roots_preserves_every_public_field() -> None:
    normalized = cyclonedx.normalize_sbom(encode(local_graph()))
    expected = graph("crate:g@0.1.0", "crate:g@0.1.0:bin-target-0", "crate:g-engine@0.1.0")
    assert isinstance(normalized, bytes)
    assert json.loads(normalized) == json.loads(encode(expected))
    assert cyclonedx.normalize_sbom(encode(local_graph("/home/builder/checkout"))) == normalized
    assert cyclonedx.normalize_sbom(normalized) == normalized


@pytest.mark.parametrize("identifier", [REGISTRY, "crate:g-engine@0.1.0", "path+file:///other/engine#g-engine@0.1.0"])
def test_duplicate_or_colliding_component_reference(identifier: str) -> None:
    inventory = local_graph()
    inventory["components"].append({**inventory["components"][0], "bom-ref": identifier})
    with pytest.raises(ValueError):
        cyclonedx.normalize_sbom(encode(inventory))


def test_unreferenced_component_still_needs_identifier() -> None:
    inventory = local_graph()
    inventory["components"].append({"type": "library", "name": "unused", "version": "1.0.0"})
    with pytest.raises(ValueError):
        cyclonedx.normalize_sbom(encode(inventory))


@pytest.mark.parametrize(
    "entry",
    [
        {},
        {"ref": "unknown"},
        {"ref": "path+file:///tmp/build/source#g@0.1.0"},
        {"ref": REGISTRY, "dependsOn": ["absent"]},
    ],
)
def test_missing_duplicate_or_unresolved_dependency(entry: dict[str, object]) -> None:
    inventory = local_graph()
    inventory["dependencies"][-1] = entry
    with pytest.raises(ValueError):
        cyclonedx.normalize_sbom(encode(inventory))


@pytest.mark.parametrize("change", [{"name": "other"}, {"version": "0.1.1"}])
def test_local_identifier_must_match_component_identity(change: dict[str, str]) -> None:
    inventory = local_graph()
    inventory["components"][0].update(change)
    with pytest.raises(ValueError):
        cyclonedx.normalize_sbom(encode(inventory))


@pytest.mark.parametrize("description", ["Source at file:///home/builder/src", "path+file:///tmp/build/source#g@0.1.0"])
def test_local_paths_outside_reference_fields_are_rejected(description: str) -> None:
    inventory = local_graph()
    inventory["components"][1]["description"] = description
    with pytest.raises(ValueError):
        cyclonedx.normalize_sbom(encode(inventory))


def test_duplicate_json_key_is_rejected_before_decoding_can_discard_it() -> None:
    contents = encode(local_graph())
    with pytest.raises(ValueError):
        cyclonedx.normalize_sbom(b'{"specVersion":"1.4",' + contents[1:])


@pytest.mark.parametrize("token", [b"NaN", b"Infinity", b"-Infinity"])
def test_invalid_json_constant_is_rejected(token: bytes) -> None:
    with pytest.raises(ValueError):
        cyclonedx.normalize_sbom(b'{"unexpected":' + token + b"," + encode(local_graph())[1:])


@pytest.mark.parametrize("version", ["1.4", "1.6"])
def test_rejects_unrecognized_specification(version: str) -> None:
    with pytest.raises(ValueError):
        cyclonedx.normalize_sbom(encode(local_graph(), version=version))
