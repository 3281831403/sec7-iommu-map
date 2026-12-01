"""IOMMU mapping tables: page aligned IOVA ranges, overlap checks, domain
isolation, exact unmapping, translation and invalidation ordering.

A mapping run walks ``requested -> validated -> mapped -> translated ->
committed`` and never edits the caller's table.
"""

from __future__ import annotations

import copy
import re

PAGE = 0x1000
MAX_IOVA = 2 ** 32 - 1
FLAGS = ("ro", "rw")
STAGES = ("requested", "validated", "mapped", "translated", "committed")

_HEX = re.compile(r"[0-9a-f]+\Z")


def _whole(value, what):
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("%s must be an integer" % what)
    return value


def _hex_value(text):
    if not isinstance(text, str) or not text.startswith("0x"):
        raise ValueError("address must be written as 0x hex")
    digits = text[2:]
    if not digits or not _HEX.match(digits):
        raise ValueError("address must be lowercase hex")
    value = int(digits, 16)
    if value > MAX_IOVA:
        raise ValueError("address out of range")
    return value


def parse_iova(text):
    """Parse a page aligned lowercase hex address."""
    value = _hex_value(text)
    if value % PAGE:
        raise ValueError("address must be page aligned")
    return value


def parse_range(text):
    """Parse a ``0xstart-0xend`` inclusive range."""
    if not isinstance(text, str) or not text:
        raise ValueError("range must be a non-empty string")
    start_text, dash, end_text = text.partition("-")
    if not dash or not start_text or not end_text:
        raise ValueError("range must be written as start-end")
    start = parse_iova(start_text)
    end = _hex_value(end_text)
    if end < start:
        raise ValueError("range end must not precede its start")
    size = end - start + 1
    if size % PAGE:
        raise ValueError("range must cover whole pages")
    return {"start": start, "end": end, "size": size}


def _overlaps(left, right):
    return left["iova"] < right["iova"] + right["size"] and right["iova"] < left["iova"] + left["size"]


def check_overlap(left, right):
    """Return whether two mapping requests overlap."""
    return _overlaps(_request(left), _request(right))


def _request(value):
    if not isinstance(value, dict):
        raise ValueError("mapping request must be a mapping")
    iova = _whole(value.get("iova"), "iova")
    pa = _whole(value.get("pa"), "pa")
    size = _whole(value.get("size"), "size")
    flags = value.get("flags", "rw")
    if not 0 <= iova <= MAX_IOVA:
        raise ValueError("iova out of range")
    if not 0 <= pa <= 2 ** 64 - 1:
        raise ValueError("pa out of range")
    if size <= 0 or size % PAGE:
        raise ValueError("size must be a positive multiple of the page size")
    if flags not in FLAGS:
        raise ValueError("flags must be ro or rw")
    return {"iova": iova, "pa": pa, "size": size, "flags": flags}


def _validate_table(table):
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
        entry = _request(item)
        for other in clean:
            if _overlaps(entry, other):
                raise ValueError("table contains overlapping mappings")
        clean.append(entry)
    return {"domain": domain, "mappings": clean}


def add_mapping(table, request):
    """Return a new table carrying one more mapping."""
    clean = _validate_table(table)
    item = _request(request)
    if request.get("domain", clean["domain"]) != clean["domain"]:
        raise ValueError("request domain does not match the table")
    for existing in clean["mappings"]:
        if _overlaps(existing, item):
            raise ValueError("mapping overlaps an existing entry")
    return {"domain": clean["domain"], "mappings": clean["mappings"] + [item]}


def remove_mapping(table, domain, iova, size):
    """Return a new table without the exactly matching mapping."""
    clean = _validate_table(table)
    domain = _whole(domain, "domain")
    iova = _whole(iova, "iova")
    size = _whole(size, "size")
    if domain != clean["domain"]:
        raise ValueError("domain does not own this table")
    for index, item in enumerate(clean["mappings"]):
        if item["iova"] == iova and item["size"] == size:
            rest = clean["mappings"][:index] + clean["mappings"][index + 1 :]
            return {"domain": clean["domain"], "mappings": rest}
    raise ValueError("no mapping matches that range exactly")


def translate(table, domain, iova, access="r"):
    """Translate one IOVA into its physical address."""
    clean = _validate_table(table)
    domain = _whole(domain, "domain")
    iova = _whole(iova, "iova")
    if access not in ("r", "w"):
        raise ValueError("access must be r or w")
    if domain != clean["domain"]:
        raise ValueError("domain does not own this table")
    for item in clean["mappings"]:
        if item["iova"] <= iova < item["iova"] + item["size"]:
            if access == "w" and item["flags"] != "rw":
                raise ValueError("mapping is read only")
            return item["pa"] + (iova - item["iova"])
    raise ValueError("no mapping covers that address")


def flush_invalidations(table):
    """Return the invalidation records in ascending address order."""
    clean = _validate_table(table)
    ordered = sorted(clean["mappings"], key=lambda item: item["iova"])
    return [{"iova": item["iova"], "size": item["size"]} for item in ordered]


def open_map(requests):
    """Open a mapping session at the requested stage."""
    if not isinstance(requests, (list, tuple)) or not requests:
        raise ValueError("at least one mapping request is required")
    return {
        "stage": "requested",
        "requests": [copy.deepcopy(item) for item in requests],
        "table": None,
        "translation": None,
        "invalidation": None,
        "committed": False,
    }


def advance_map(session, stage, payload=None):
    """Return a new mapping session moved exactly one stage forward."""
    if not isinstance(session, dict) or session.get("stage") not in STAGES:
        raise ValueError("session must be a live mapping run")
    if not isinstance(stage, str) or stage not in STAGES:
        raise ValueError("unknown stage")
    current = session["stage"]
    current_index = STAGES.index(current)
    target_index = STAGES.index(stage)
    if target_index <= current_index:
        raise ValueError("mapping stages only move forward")
    if target_index > current_index + 1:
        raise ValueError("mapping stages advance one step at a time")
    state = copy.deepcopy(session)
    if stage == "validated":
        if payload is not None:
            raise ValueError("validation takes no payload")
        for request in state["requests"]:
            _request(request)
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
            raise ValueError("translation needs at least one probe")
        results = []
        for probe in payload:
            if not isinstance(probe, dict):
                raise ValueError("probes must be mappings")
            results.append(
                translate(
                    state["table"],
                    probe.get("domain", state["table"]["domain"]),
                    _whole(probe.get("iova"), "probe iova"),
                    probe.get("access", "r"),
                )
            )
        state["translation"] = results
    else:
        if payload is not None:
            raise ValueError("commit takes no payload")
        if state["table"] is None:
            raise ValueError("nothing has been mapped yet")
        state["invalidation"] = flush_invalidations(state["table"])
        state["committed"] = True
    state["stage"] = stage
    return state