"""Stream paper parity inputs and index their complete keys in a caller-owned SQLite database."""

from __future__ import annotations

import enum
import json
import typing

import polars as pl

import tests.parity.harness as parity

if typing.TYPE_CHECKING:
    import collections.abc
    import sqlite3
    from pathlib import Path

BATCH_SIZE = 8192
KEYS = parity.VARIANT_KEY_COLUMNS
KEY_LIST = ", ".join(KEYS)
DIFFERENCE_SCHEMA = {
    **{column: parity.REGENIE_SCHEMA_OVERRIDES[column] for column in KEYS},
    "upstream_count": pl.get_index_type(),
    "native_count": pl.get_index_type(),
}


class TableName(enum.StrEnum):
    """Names reserved for independent parity inputs."""

    UPSTREAM = "upstream"
    NATIVE = "native"
    SCORES = "scores"
    NATIVE_SCORES = "native_scores"


def reference_batches(path: Path) -> collections.abc.Iterator[pl.DataFrame]:
    """Read ordered REGENIE rows with one consistent schema, including a header-only table."""
    source = pl.scan_csv(
        path,
        separator=" ",
        null_values="NA",
        schema_overrides=parity.REGENIE_SCHEMA_OVERRIDES,
        glob=False,
    )
    emitted = False
    for batch in source.collect_batches(chunk_size=BATCH_SIZE, engine="streaming"):
        if batch.height:
            emitted = True
            yield from batch.iter_slices(BATCH_SIZE)
    if not emitted:
        yield pl.DataFrame(schema=source.collect_schema())


def native_batches(paths: tuple[Path, ...]) -> collections.abc.Iterator[pl.DataFrame]:
    """Decode Parquet in part order and retain the schema of empty parts."""
    import pyarrow.parquet

    schema = None
    for path in paths:
        with pyarrow.parquet.ParquetFile(path) as reader:
            # Compare raw schemas before canonicalization, just like vertical concat.
            current = pl.DataFrame(reader.schema_arrow.empty_table()).schema
            if schema is None:
                schema = current
            elif current != schema:
                raise ValueError("Inconsistent schema across native Parquet parts")
            if not reader.metadata.num_rows:
                yield pl.DataFrame(reader.schema_arrow.empty_table())
                continue
            for batch in reader.iter_batches(batch_size=BATCH_SIZE, use_threads=False):
                yield pl.DataFrame(batch)


class DiskTable:
    """Preserve duplicates in a nonunique index and sort one input by its complete key."""

    def __init__(self, connection: sqlite3.Connection, name: TableName) -> None:
        """Create one input table without changing the caller's transaction or cache policy."""
        self.connection = connection
        self.name = TableName(name)
        self.schema: pl.Schema | None = None
        connection.execute(
            f"CREATE TABLE {self.name} (CHROM TEXT, GENPOS INTEGER, ID TEXT, ALLELE0 TEXT, ALLELE1 TEXT, payload TEXT)"
        )
        connection.execute(f"CREATE INDEX {self.name}_keys ON {self.name} ({KEY_LIST})")

    def append(self, frame: pl.DataFrame) -> None:
        """Index canonical keys and retain the original non-key values and column types."""
        if self.schema is None:
            self.schema = frame.schema
        elif frame.schema != self.schema:
            raise ValueError(f"Inconsistent schema across {self.name} batches")
        # SQLite REAL maps NaN to NULL and loses signed zero. A private JSON payload
        # round-trips these IEEE values, plus infinities, separately from actual nulls.
        ordered = frame.select(*KEYS, pl.exclude(*KEYS))
        try:
            self.connection.executemany(
                f"INSERT INTO {self.name} VALUES (?, ?, ?, ?, ?, ?)",
                ((*row[: len(KEYS)], json.dumps(row[len(KEYS) :])) for row in ordered.iter_rows()),
            )
        except TypeError as error:
            raise ValueError(f"Unsupported value in {self.name} comparison columns") from error

    def batches(self) -> collections.abc.Iterator[pl.DataFrame]:
        """Stream sorted rows, breaking duplicate-key ties by insertion order."""
        if self.schema is None:
            return
        columns = dict.fromkeys([*KEYS, *self.schema])
        ordered_schema = {column: self.schema[column] for column in columns}
        cursor = self.connection.execute(f"SELECT {KEY_LIST}, payload FROM {self.name} ORDER BY {KEY_LIST}, rowid")
        emitted = False
        while rows := cursor.fetchmany(BATCH_SIZE):
            emitted = True
            decoded = [(*row[:-1], *json.loads(row[-1])) for row in rows]
            yield pl.DataFrame(decoded, schema=ordered_schema, orient="row").select(self.schema.names())
        if not emitted:
            yield pl.DataFrame(schema=self.schema)


# Each input groups its own null-bearing keys. A full Polars join does not
# match a null on one side to a null on the other, even at the same position.
KEY_DIFFERENCES = f"""
    SELECT {KEY_LIST}, SUM(side = 0) AS upstream_count, SUM(side = 1) AS native_count
    FROM (
        SELECT {KEY_LIST}, 0 AS side FROM {TableName.UPSTREAM}
        UNION ALL
        SELECT {KEY_LIST}, 1 AS side FROM {TableName.NATIVE}
    )
    GROUP BY {KEY_LIST}, CASE WHEN {" OR ".join(f"{column} IS NULL" for column in KEYS)} THEN side END
    HAVING upstream_count != 1 OR native_count != 1
"""


def key_differences(connection: sqlite3.Connection) -> collections.abc.Iterator[pl.DataFrame]:
    """Stream all missing and repeated composite keys, with both original multiplicities."""
    cursor = connection.execute(f"{KEY_DIFFERENCES} ORDER BY {KEY_LIST}, upstream_count")
    while rows := cursor.fetchmany(BATCH_SIZE):
        yield pl.DataFrame(rows, schema=DIFFERENCE_SCHEMA, orient="row")


def reversed_allele_pairs(connection: sqlite3.Connection) -> int:
    """Count opposite allele orders only among distinct keys missing from the other input."""
    result = connection.execute(
        f"""
        WITH differences AS ({KEY_DIFFERENCES})
        SELECT COUNT(*) FROM differences AS upstream_only
        JOIN differences AS native_only
          ON upstream_only.CHROM = native_only.CHROM
         AND upstream_only.GENPOS = native_only.GENPOS
         AND upstream_only.ID = native_only.ID
         AND upstream_only.ALLELE0 = native_only.ALLELE1
         AND upstream_only.ALLELE1 = native_only.ALLELE0
        WHERE upstream_only.native_count = 0 AND native_only.upstream_count = 0
        """
    )
    return int(result.fetchone()[0])


def scores_duplicate_keys(connection: sqlite3.Connection, table: TableName = TableName.SCORES) -> int:
    """Count distinct score-only keys with multiplicity greater than one."""
    result = connection.execute(f"SELECT COUNT(*) FROM (SELECT 1 FROM {table} GROUP BY {KEY_LIST} HAVING COUNT(*) > 1)")
    return int(result.fetchone()[0])
