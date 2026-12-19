"""Normalize workspace identities in Maturin's CycloneDX 1.5 dependency graph."""

from __future__ import annotations

import json
import math
import re
import typing
import urllib.parse

type Document = dict[str, object]

WORKSPACE = re.compile(
    r"path\+file:///[^#?\s]+#(?P<crate>g(?:-[a-z0-9]+)*)@(?P<version>[0-9][A-Za-z0-9.+-]*)(?P<target> bin-target-0)?"
)
RELATIVE_PACKAGE = re.compile(
    r"pkg:cargo/g(?:-[a-z0-9]+)*@[0-9][A-Za-z0-9.+-]*\?download_url=file://(?:\.(?:#src/lib\.rs)?|crates/[a-z0-9-]+)"
)


def unique_fields(pairs: list[tuple[str, object]]) -> Document:
    """Reject duplicate JSON fields before the decoder can silently discard one."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate CycloneDX field")
    return result


def invalid_constant(value: str) -> typing.Never:
    """Reject NaN and infinities, which are not standard JSON values."""
    raise ValueError(f"Invalid JSON number in CycloneDX: {value}")


def document(value: object) -> Document:
    """Require a JSON object at a graph node."""
    if not isinstance(value, dict):
        raise ValueError("Expected a CycloneDX object")
    return typing.cast("Document", value)


def array(value: object) -> list[object]:
    """Require a JSON array and preserve its order."""
    if not isinstance(value, list):
        raise ValueError("Expected a CycloneDX array")
    return typing.cast("list[object]", value)


def identifier(value: object) -> str:
    """Require one nonempty component or dependency reference."""
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("Missing or invalid CycloneDX reference")
    return value


def workspace_reference(component: Document, original: str, parent: str) -> str:
    """Replace only recognized Cargo workspace identities matching their declared components."""
    if not original.startswith("path+"):
        return original
    match = WORKSPACE.fullmatch(original)
    if not match or component.get("version") != match["version"]:
        raise ValueError("Unrecognized workspace reference or version")
    crate = match["crate"]
    if match["target"]:
        if crate != "g" or original != parent + " bin-target-0" or component.get("name") != "_core":
            raise ValueError("Unexpected workspace binary target")
    elif component.get("name") != crate:
        raise ValueError("Workspace reference and component name differ")
    return f"crate:{crate}@{match['version']}" + (":bin-target-0" if match["target"] else "")


def check_locations(value: object, field: str = "") -> None:
    """Allow Maturin's relative package URLs but reject residual local paths, including escaped ones."""
    if isinstance(value, dict):
        for key, item in document(value).items():
            check_locations(key)
            check_locations(item, key)
    elif isinstance(value, list):
        for item in array(value):
            check_locations(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Invalid nonfinite CycloneDX number")
    elif isinstance(value, str):
        if field == "purl" and RELATIVE_PACKAGE.fullmatch(value):
            return
        decoded = urllib.parse.unquote(value)
        if re.search(r"^file:|file:[/\\]|path\+file:|^(?:/|[a-z]:[/\\]|\\\\)", decoded, re.IGNORECASE):
            raise ValueError("Local path remains in CycloneDX data")


def normalize_sbom(contents: bytes) -> bytes:
    """Replace Cargo workspace paths without reformatting the surrounding graph.

    Args:
        contents: UTF-8 CycloneDX data from a Maturin wheel.

    Returns:
        Original document bytes with only verified reference strings replaced.

    Raises:
        ValueError: The graph is ambiguous, incomplete, or contains unsupported local paths.

    """
    graph = document(
        json.loads(contents.decode("utf-8"), object_pairs_hook=unique_fields, parse_constant=invalid_constant)
    )
    if graph.get("bomFormat") != "CycloneDX" or graph.get("specVersion") != "1.5":
        raise ValueError("Expected CycloneDX 1.5")
    parent = document(document(graph.get("metadata")).get("component"))
    root = identifier(parent.get("bom-ref"))
    names: dict[str, str] = {}
    for item in [parent, *array(parent.get("components", [])), *array(graph.get("components"))]:
        component = document(item)
        if component is not parent and component.get("components", []) != []:
            raise ValueError("Unexpected nested CycloneDX components")
        original = identifier(component.get("bom-ref"))
        if original in names:
            raise ValueError("Duplicate CycloneDX component reference")
        names[original] = workspace_reference(component, original, root)
        component["bom-ref"] = names[original]
    if len(set(names.values())) != len(names):
        raise ValueError("Normalized CycloneDX references collide")

    owners: set[str] = set()
    for item in array(graph.get("dependencies")):
        dependency = document(item)
        owner = identifier(dependency.get("ref"))
        if owner in owners or owner not in names or dependency.keys() - {"ref", "dependsOn"}:
            raise ValueError("Duplicate, unknown, or unsupported CycloneDX dependency")
        owners.add(owner)
        dependency["ref"] = names[owner]
        targets = array(dependency.get("dependsOn", []))
        for position, target in enumerate(targets):
            reference = identifier(target)
            if reference not in names:
                raise ValueError("Unresolved CycloneDX dependency target")
            targets[position] = names[reference]

    check_locations(graph)
    # Maturin uses canonical JSON string tokens for Cargo identities. Validate the byte
    # substitution against independent field edits, then require an exact inverse.
    changes = {json.dumps(old).encode(): json.dumps(new).encode() for old, new in names.items() if old != new}
    updated = contents
    for old, new in changes.items():
        updated = updated.replace(old, new)
    if json.loads(updated, object_pairs_hook=unique_fields) != graph:
        raise ValueError("CycloneDX replacement outside supported reference fields")
    restored = updated
    for old, new in changes.items():
        restored = restored.replace(new, old)
    if restored != contents:
        raise ValueError("Non-reversible CycloneDX reference replacement")
    return updated
