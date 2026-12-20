"""Checks for fresh, single-phenotype scans with a required direct decoder."""


def verified_chunk_counts(execution: dict[str, object], committed: object, *, gpu: bool, firth: bool) -> bool:
    """Require one direct decode per committed chunk and candidates only for the Firth control."""
    if type(committed) is not int or committed <= 0:
        return False
    candidates = execution.get("firth_candidate_count")
    if type(candidates) is not int or (candidates <= 0 if firth else candidates != 0):
        return False
    expected = {
        "processed_chunk_count": committed,
        "host_decode_count": 0 if gpu else committed,
        "nvcomp_decode_count": committed if gpu else 0,
        "shared_source_decode_count": 0,
    }
    return all(type(execution.get(key)) is int and execution[key] == count for key, count in expected.items())
