"""IOMMU mapping tables: page aligned IOVA ranges, overlap checks, domain
isolation, exact unmapping, translation and invalidation ordering.

A mapping run walks ``requested -> validated -> mapped -> translated ->
committed`` and never edits the caller's table or session.
"""

from __future__ import annotations

import copy
import re

PAGE = 0x1000
MAX_IOVA = 2 ** 32 - 1
MAX_PA = 2 ** 64 - 1
FLAGS = ("ro", "rw")
ACCESS_TYPES = ("r", "w")
STAGES = ("requested", "validated", "mapped", "translated", "committed")

# Lowercase hex digits only.  The ``0x`` prefix is matched case-sensitively on
# the original text so that ``0X`` and bare numbers are rejected.
_HEX = re.compile(r"[0-9a-f]+\Z")


def _whole(value, what):
    """Require a genuine integer (``bool`` is rejected as a side effect)."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("%s must be an integer" % what)
    return value


def _hex_value(text):
    """Decode a strict ``0x`` + lowercase-hex address bounded to 32 bits."""
    if not isinstance(text, str) or not text.startswith("0x"):
        raise ValueError("address must be written as 0x followed by lowercase hex")
    digits = text[2:]
    if not digits or not _HEX.match(digits):
        raise ValueError("address digits must be lowercase hexadecimal")
    value = int(digits, 16)
    if value > MAX_IOVA:
        raise ValueError("address value must not exceed 32 bits")
    return value


def parse_iova(text):
    """Parse a ``0x`` lowercase-hex address that is 4 KiB page aligned."""
    value = _hex_value(text)
    if value % PAGE != 0:
        raise ValueError("address must be aligned to a 4 KiB page boundary")
    return value


def parse_range(text):
    """Parse an inclusive ``0xstart-0xend`` whole-page span.

    The notation names the first byte (``start``, page aligned) and the last
    byte (``end``) of the covered span, so the length
    ``end - start + 1`` must be a positive multiple of ``PAGE``.
    """
    if not isinstance(text, str) or not text:
        raise ValueError("range must be a non-empty string")
    start_text, dash, end_text = text.partition("-")
    if not dash or not start_text or not end_text:
        raise ValueError("range must be written as start-end")
    start = parse_iova(start_text)
    end = _hex_value(end_text)
    if end < start:
        raise ValueError("range end must not be smaller than its start")
    size = end - start + 1
    if size <= 0 or size % PAGE != 0:
        raise ValueError("range length must be a positive multiple of the page size")
    return {"start": start, "end": end, "size": size}


def _overlaps(left, right):
    """True iff two half-open byte intervals ``[iova, iova+size)`` intersect.

    Intervals that merely touch at a boundary (one ends where the other
    begins) are adjacent, not overlapping.
    """
    return (
        left["iova"] < right["iova"] + right["size"]
        and right["iova"] < left["iova"] + left["size"]
    )


def check_overlap(left, right):
    """Return whether two mapping requests genuinely intersect."""
    return _overlaps(_request(left), _request(right))


def _request(value):
    """Validate the fields of one mapping request and return a clean copy."""
    if not isinstance(value, dict):
        raise ValueError("mapping request must be a mapping")
    iova = _whole(value.get("iova"), "iova")
    pa = _whole(value.get("pa"), "pa")
    size = _whole(value.get("size"), "size")
    flags = value.get("flags", "rw")
    if not 0 <= iova <= MAX_IOVA:
        raise ValueError("iova out of the 32-bit address range")
    if not 0 <= pa <= MAX_PA:
        raise ValueError("physical address out of the 64-bit range")
    if size <= 0 or size % PAGE != 0:
        raise ValueError("size must be a positive multiple of the 4 KiB page size")
    if flags not in FLAGS:
        raise ValueError("flags must be one of 'ro' or 'rw'")
    return {"iova": iova, "pa": pa, "size": size, "flags": flags}


def _aligned_request(value):
    """Validate a request and require both address bases to be page aligned."""
    entry = _request(value)
    if entry["iova"] % PAGE != 0 or entry["pa"] % PAGE != 0:
        raise ValueError("mapping addresses must be aligned to a 4 KiB page")
    return entry


def _request_domain(value):
    """Return an optional explicit domain carried by a request."""
    domain = value.get("domain")
    if domain is None:
        return None
    return _whole(domain, "domain")


def _validate_table(table):
    """Validate a table and return a fresh, cleaned copy of it."""
    if not isinstance(table, dict):
        raise ValueError("table must be a mapping")
    domain = _whole(table.get("domain"), "domain")
    if domain < 0:
        raise ValueError("domain must not be negative")
    mappings = table.get("mappings")
    if not isinstance(mappings, (list, tuple)):
        raise ValueError("mappings must be a sequence")
    clean = []
    for item in mappings:
        entry = _aligned_request(item)
        for other in clean:
            if _overlaps(entry, other):
                raise ValueError("table contains overlapping mappings")
        clean.append(entry)
    return {"domain": domain, "mappings": clean}


def add_mapping(table, request):
    """Return a new table carrying ``request`` appended in add order.

    The caller's table (and its mappings) is never modified.  The request's
    optional ``domain`` must agree with the table's domain, and the new
    mapping must not intersect any existing mapping.
    """
    clean = _validate_table(table)
    item = _aligned_request(request)
    request_domain = _request_domain(request)
    if request_domain is not None and request_domain != clean["domain"]:
        raise ValueError("request domain does not match the table domain")
    for existing in clean["mappings"]:
        if _overlaps(existing, item):
            raise ValueError("mapping overlaps an existing mapping")
    return {"domain": clean["domain"], "mappings": clean["mappings"] + [item]}


def remove_mapping(table, domain, iova, size):
    """Return a new table with the exactly matching mapping removed.

    Match requires the same domain and the exact ``(iova, size)`` pair; a
    partial range, an unknown mapping or a domain mismatch all raise.
    """
    clean = _validate_table(table)
    domain = _whole(domain, "domain")
    iova = _whole(iova, "iova")
    size = _whole(size, "size")
    if domain != clean["domain"]:
        raise ValueError("domain does not own this table")
    for index, item in enumerate(clean["mappings"]):
        if item["iova"] == iova and item["size"] == size:
            return {
                "domain": clean["domain"],
                "mappings": clean["mappings"][:index] + clean["mappings"][index + 1 :],
            }
    raise ValueError("no mapping matches the given start and length exactly")


def translate(table, domain, iova, access="r"):
    """Translate one IOVA to its physical address.

    The physical result is the mapping's physical base plus the offset of
    ``iova`` inside the mapping.  Uncovered addresses and writes to read-only
    mappings raise ``ValueError``; access is ``"r"`` or ``"w"``.
    """
    clean = _validate_table(table)
    domain = _whole(domain, "domain")
    iova = _whole(iova, "iova")
    if access not in ACCESS_TYPES:
        raise ValueError("access type must be 'r' (read) or 'w' (write)")
    if domain != clean["domain"]:
        raise ValueError("domain does not own this table")
    for item in clean["mappings"]:
        if item["iova"] <= iova < item["iova"] + item["size"]:
            if access == "w" and item["flags"] != "rw":
                raise ValueError("write access to a read-only mapping is denied")
            return item["pa"] + (iova - item["iova"])
    raise ValueError("address is outside every mapping in the table")


def flush_invalidations(table):
    """Return invalidation records ``[{"iova", "size"}, ...]`` by ascending IOVA."""
    clean = _validate_table(table)
    ordered = sorted(clean["mappings"], key=lambda item: item["iova"])
    return [{"iova": item["iova"], "size": item["size"]} for item in ordered]


def open_map(requests):
    """Open a mapping session at the ``requested`` stage."""
    if not isinstance(requests, (list, tuple)) or not requests:
        raise ValueError("at least one mapping request is required")
    return {
        "stage": STAGES[0],
        "requests": [copy.deepcopy(item) for item in requests],
        "table": None,
        "translation": None,
        "invalidation": None,
        "committed": False,
    }


def advance_map(session, stage, payload=None):
    """Advance a session by exactly one pipeline stage and return a new session.

    Stages are ``requested -> validated -> mapped -> translated ->
    committed``.  Skipping a stage, repeating the current stage or moving
    backwards raises ``ValueError`` and leaves the supplied session untouched.
    """
    if not isinstance(session, dict) or session.get("stage") not in STAGES:
        raise ValueError("session must be a live mapping run")
    if not isinstance(stage, str) or stage not in STAGES:
        raise ValueError("unknown pipeline stage")
    current = session["stage"]
    current_index = STAGES.index(current)
    target_index = STAGES.index(stage)
    if target_index <= current_index:
        raise ValueError("mapping stages only move forward")
    if target_index != current_index + 1:
        raise ValueError("mapping stages must advance exactly one step")

    # Work on a copy: any failure below must leave the caller's session as it
    # was on entry.
    state = copy.deepcopy(session)

    if stage == "validated":
        if payload is not None:
            raise ValueError("validation takes no payload")
        for request in state["requests"]:
            _aligned_request(request)

    elif stage == "mapped":
        if payload is not None:
            raise ValueError("mapping takes no payload")
        domain = _whole(state["requests"][0].get("domain", 0), "domain")
        table = {"domain": domain, "mappings": []}
        for request in state["requests"]:
            table = add_mapping(table, request)
        state["table"] = table

    elif stage == "translated":
        if not isinstance(payload, (list, tuple)) or not payload:
            raise ValueError("translation requires at least one probe")
        results = []
        for probe in payload:
            if not isinstance(probe, dict):
                raise ValueError("translation probes must be mappings")
            results.append(
                translate(
                    state["table"],
                    probe.get("domain", state["table"]["domain"]),
                    _whole(probe.get("iova"), "probe iova"),
                    probe.get("access", "r"),
                )
            )
        state["translation"] = results

    else:  # committed
        if payload is not None:
            raise ValueError("commit takes no payload")
        if state["table"] is None:
            raise ValueError("cannot commit before the mappings are installed")
        state["invalidation"] = flush_invalidations(state["table"])
        state["committed"] = True

    state["stage"] = stage
    return state
