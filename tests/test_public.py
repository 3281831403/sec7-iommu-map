"""Public contract tests for IOMMU mapping tables."""

from __future__ import annotations

import pytest

from iommu import (
    add_mapping,
    advance_map,
    check_overlap,
    open_map,
    parse_iova,
    parse_range,
    remove_mapping,
    translate,
)


def mapping(iova=0x1000, pa=0x80000000, size=0x1000, flags="rw"):
    return {"iova": iova, "pa": pa, "size": size, "flags": flags}


def table(mappings=(), domain=1):
    return {"domain": domain, "mappings": [dict(item) for item in mappings]}


def test_ranges_are_page_aligned_and_ordered() -> None:
    assert parse_range("0x1000-0x2fff") == {"start": 0x1000, "end": 0x2FFF, "size": 0x2000}
    with pytest.raises(ValueError):
        parse_iova("0x1100")
    with pytest.raises(ValueError):
        parse_range("0x3000-0x1000")


def test_addresses_and_adjacency() -> None:
    assert parse_iova("0x1000") == 0x1000
    with pytest.raises(ValueError):
        parse_iova("0X1000")
    assert (
        check_overlap(mapping(iova=0x1000), mapping(iova=0x2000)) is False
    )
    assert check_overlap(mapping(iova=0x1000), mapping(iova=0x1800)) is True


def test_mapping_requests_are_strict() -> None:
    base = table()
    grown = add_mapping(base, mapping())
    assert grown["mappings"] == [mapping()]
    assert base["mappings"] == []
    with pytest.raises(ValueError):
        add_mapping(base, mapping(flags="rwx"))
    with pytest.raises(ValueError):
        add_mapping(base, mapping(size=0x800))
    with pytest.raises(ValueError):
        add_mapping(grown, mapping())


def test_unmapping_and_translation_are_exact() -> None:
    base = table([mapping(iova=0x1000, size=0x2000)])
    with pytest.raises(ValueError):
        remove_mapping(base, 1, 0x1000, 0x1000)
    emptied = remove_mapping(base, 1, 0x1000, 0x2000)
    assert emptied["mappings"] == []
    assert base["mappings"] == [mapping(iova=0x1000, size=0x2000)]
    assert translate(base, 1, 0x1400) == 0x80000400
    with pytest.raises(ValueError):
        translate(base, 1, 0x4000)


def test_mapping_stages_run_in_order() -> None:
    session = open_map([mapping()])
    with pytest.raises(ValueError):
        advance_map(session, "mapped")
    assert session["stage"] == "requested"
    validated = advance_map(session, "validated")
    assert validated["stage"] == "validated"
    with pytest.raises(ValueError):
        advance_map(validated, "requested")
    assert validated["stage"] == "validated"