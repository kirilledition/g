"""Verify the pinned eligibility evidence accompanying a frozen INFO panel."""

from __future__ import annotations

import hashlib
import json
import re
import typing

from tooling.workbench import manifest, storage

if typing.TYPE_CHECKING:
    from pathlib import Path


def require_digest(document: dict[str, manifest.JsonValue], name: str) -> str:
    """Require the canonical lowercase digest used for files and ordered sample sets."""
    value = manifest.text(document[name], name)
    if not manifest.SHA256_PATTERN.fullmatch(value):
        raise ValueError("Invalid selection input digest.")
    return value


def validate_totals(
    document: dict[str, manifest.JsonValue], total: int, selected: int, source_sample_count: int | None
) -> None:
    """Reconcile counts of eligible variants by sample set and by number of passing sets."""
    quality = document["quality"]
    histogram = document["eligible_histogram"]
    if (
        not isinstance(quality, list)
        or not quality
        or not isinstance(histogram, list)
        or len(histogram) != len(quality) + 1
    ):
        raise ValueError("Expected a nonempty sample set list and a complete eligibility histogram.")
    counts: list[int] = []
    for count in histogram:
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError("Expected nonnegative integer histogram counts.")
        counts.append(count)
    if sum(counts) != total or counts[-1] != selected:
        raise ValueError("Eligibility histogram differs from the panel counts.")
    fields = {"label", "sample_list_sha256", "table_sha256", "eligible_count"}
    if source_sample_count is not None:
        fields.update({"sample_count", "sample_set_fingerprint", "undefined_count"})
    labels: set[str] = set()
    fingerprints: set[str] = set()
    passing_counts: list[int] = []
    for entry in quality:
        source = manifest.mapping(entry, "quality")
        manifest.fields(source, fields, set(), "quality")
        label = manifest.text(source["label"], "label")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", label) or label in labels:
            raise ValueError("Expected distinct, valid analysis labels.")
        labels.add(label)
        for name in ("sample_list_sha256", "table_sha256"):
            require_digest(source, name)
        passing = manifest.positive_integer(source["eligible_count"], "eligible_count")
        if not selected <= passing <= total - counts[0]:
            raise ValueError("Eligibility count outside the intersection and union bounds.")
        if source_sample_count is not None:
            if manifest.positive_integer(source["sample_count"], "sample_count") > source_sample_count:
                raise ValueError("Selected sample count exceeds the Oxford SAMPLE size.")
            fingerprint = require_digest(source, "sample_set_fingerprint")
            if fingerprint in fingerprints:
                raise ValueError("Expected distinct sample sets.")
            fingerprints.add(fingerprint)
            undefined = source["undefined_count"]
            if type(undefined) is not int or undefined < 0 or passing + undefined > total:
                raise ValueError("Invalid count of undefined INFO values.")
            if document["min_info"] == 0 and passing + undefined != total:
                raise ValueError("A zero cutoff must retain all sites with defined INFO.")
        passing_counts.append(passing)
    # In any k sets, a site passing in j sets contributes at most min(k, j).
    # Check the k largest sets together, updating this bound in one scan.
    cumulative = 0
    capacity = 0
    remaining = total
    for index, passing in enumerate(sorted(passing_counts, reverse=True)):
        remaining -= counts[index]
        capacity += remaining
        cumulative += passing
        if cumulative > capacity:
            raise ValueError("Per-set counts cannot produce the reported histogram.")
    if cumulative != capacity:
        raise ValueError("Quality summaries disagree with the eligibility histogram.")


def verify_selection(
    path: Path,
    expected_sha256: str,
    source_bgen_sha256: str,
    source_variant_count: int,
    ordered_keys_sha256: str,
    selected_variant_count: int,
    *,
    source_sample_sha256: str | None = None,
    source_sample_count: int | None = None,
) -> None:
    """Require an exact source and ordered intersection match before using a pinned selection."""
    # Reject a mismatched large file in bounded memory before loading its JSON.
    if storage.file_digest(path).sha256 != expected_sha256:
        raise ValueError("Selection receipt SHA-256 differs.")
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected_sha256:
        raise ValueError("Selection receipt SHA-256 differs.")
    document = manifest.mapping(json.loads(contents, object_pairs_hook=manifest.reject_duplicate_keys), "selection")
    fields = {
        "schema_version",
        "source_bgen_sha256",
        "source_variant_count",
        "selected_keys_sha256",
        "selected_variant_count",
        "quality",
        "eligible_histogram",
        "min_info",
    }
    version = manifest.positive_integer(document.get("schema_version"), "schema_version")
    if version == 2:
        fields.update({"source_sample_sha256", "source_sample_count", "decoder_sha256", "metric", "undefined_info"})
    elif version != 1:
        raise ValueError("Unsupported INFO selection schema version.")
    manifest.fields(document, fields, set(), "selection")
    if (
        document["source_bgen_sha256"] != source_bgen_sha256
        or manifest.positive_integer(document["source_variant_count"], "source_variant_count") != source_variant_count
        or document["selected_keys_sha256"] != ordered_keys_sha256
        or manifest.positive_integer(document["selected_variant_count"], "selected_variant_count")
        != selected_variant_count
    ):
        raise ValueError("Selection source or selected sites differ from the panel.")
    minimum = document["min_info"]
    if isinstance(minimum, bool) or not isinstance(minimum, int | float) or not 0 <= minimum <= 1:
        raise ValueError("Invalid INFO threshold.")
    dosage_sample_count = None
    if version == 2:
        dosage_sample_count = manifest.positive_integer(document["source_sample_count"], "source_sample_count")
        if (
            require_digest(document, "source_sample_sha256") != source_sample_sha256
            or dosage_sample_count != source_sample_count
        ):
            raise ValueError("Selection Oxford SAMPLE differs from the panel.")
        require_digest(document, "decoder_sha256")
        if document["metric"] != "g_dosage_variance_f32" or document["undefined_info"] != "exclude":
            raise ValueError("Unexpected dosage INFO metric or undefined-value policy.")
    elif minimum == 0 and selected_variant_count != source_variant_count:
        raise ValueError("A zero cutoff must retain every source site.")
    validate_totals(document, source_variant_count, selected_variant_count, dosage_sample_count)
