"""Stream the native Step 2 schema and row checks at the publication boundary."""

from __future__ import annotations

import typing

import numpy as np
import pyarrow as pa
import pyarrow.parquet

if typing.TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt


# Keep the public logical types in sync with crates/output/src/schema.rs.
ASSOCIATION_SCHEMA = pa.schema(
    [
        pa.field("CHROM", pa.string(), nullable=False),
        pa.field("GENPOS", pa.int64(), nullable=False),
        pa.field("ID", pa.string(), nullable=False),
        pa.field("ALLELE0", pa.string(), nullable=False),
        pa.field("ALLELE1", pa.string(), nullable=False),
        pa.field("A1FREQ", pa.float32(), nullable=False),
        pa.field("INFO", pa.float32(), nullable=True),
        pa.field("N", pa.int32(), nullable=False),
        pa.field("BETA", pa.float32(), nullable=False),
        pa.field("SE", pa.float32(), nullable=False),
        pa.field("CHISQ", pa.float32(), nullable=False),
        pa.field("LOG10P", pa.float32(), nullable=False),
        pa.field("CORRECTION_METHOD", pa.string(), nullable=False),
        pa.field("CORRECTION_STATUS", pa.string(), nullable=False),
    ]
)


def require_all_rows(condition: npt.NDArray[np.bool_], field: str, path: Path) -> None:
    """Reject inconsistent rows without exposing identifying fields or values."""
    if not np.all(condition):
        raise ValueError(f"Invalid {field} in Parquet part: {path}")


def validate_batch(batch: pa.RecordBatch, path: Path, sample_count: int, *, allow_firth: bool) -> None:
    """Validate all decoded columns, including the status-specific NaN contract."""
    batch.validate(full=True)
    for field, column in zip(ASSOCIATION_SCHEMA, batch.columns, strict=True):
        if not field.nullable and column.null_count:
            raise ValueError(f"Unexpected null in Parquet column {field.name}: {path}")
    position = batch.column("GENPOS").to_numpy()
    require_all_rows((position >= 0) & (position <= 2**32 - 1), "GENPOS", path)
    for name in ("A1FREQ", "INFO"):
        values = batch.column(name).drop_null().to_numpy()
        require_all_rows((values >= 0) & (values <= 1), name, path)
    counts = batch.column("N").to_numpy()
    require_all_rows((counts >= 0) & (counts <= sample_count), "N", path)
    method = batch.column("CORRECTION_METHOD").to_numpy(zero_copy_only=False)
    score = method == "score"
    valid_method = score | (method == "firth_approximate") if allow_firth else score
    require_all_rows(valid_method, "CORRECTION_METHOD", path)
    status = batch.column("CORRECTION_STATUS").to_numpy(zero_copy_only=False)
    success = status == "success"
    failed = status == "failed"
    require_all_rows(success | failed, "CORRECTION_STATUS", path)
    require_all_rows(failed | (counts > 0), "successful N", path)
    for name in ("BETA", "SE", "CHISQ", "LOG10P"):
        values = batch.column(name).to_numpy()
        valid_success = np.isfinite(values)
        valid_failure = np.isnan(values)
        if name == "BETA":
            # A failed score can retain a finite effect estimate.
            valid_failure |= score & valid_success
        else:
            valid_success &= (values > 0) if name == "SE" else (values >= 0)
        require_all_rows(np.where(success, valid_success, valid_failure), name, path)


def validate_association_rows(
    reader: pyarrow.parquet.ParquetFile, path: Path, sample_count: int, *, allow_firth: bool
) -> None:
    """Check the ordered schema, decode every data page and reconcile the physical row count."""
    if not reader.schema_arrow.equals(ASSOCIATION_SCHEMA, check_metadata=False):
        raise ValueError(f"Parquet schema differs from the native Step 2 schema: {path}")
    decoded_rows = 0
    for batch in reader.iter_batches(batch_size=65_536, use_threads=False):
        if batch.num_rows:
            validate_batch(batch, path, sample_count, allow_firth=allow_firth)
            decoded_rows += batch.num_rows
    if decoded_rows != reader.metadata.num_rows:
        raise ValueError(f"Parquet decoded row count differs from the footer: {path}")
