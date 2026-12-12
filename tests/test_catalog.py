"""Catalog loading and the test-type mapping.

The mapping has its own tests because the first version of it looked correct and
silently lost 17 items: it derived the letter from the type name's first character,
which breaks for "Assessment Exercises" (E, not A) and for the "Judgment"/"Judgement"
spelling difference between the catalog and the contract.
"""
import json

import pytest

from app.catalog import TYPE_CODES, Catalog, type_code

CATALOG_PATH = "data/shl_product_catalog.json"


@pytest.fixture(scope="module")
def catalog():
    return Catalog.load(CATALOG_PATH)


def test_catalog_loads(catalog):
    assert len(catalog) == 377


def test_loader_tolerates_raw_control_characters(tmp_path):
    """An earlier copy of this catalog had a literal newline inside a product name and
    would not parse with a strict reader. The shipped file is clean, but the loader
    stays tolerant so a future re-scrape cannot take the service down at startup."""
    broken = tmp_path / "broken.json"
    raw = ('[{"name": "Microsoft' + chr(10) + '    365", "link": '
           '"https://www.shl.com/x/a/", "keys": ["Knowledge & Skills"]}]')
    broken.write_text(raw, encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        json.loads(broken.read_text(encoding="utf-8"))
    loaded = Catalog.load(str(broken))
    assert [i.name for i in loaded.items] == ["Microsoft 365"]


def test_names_have_no_embedded_newlines(catalog):
    assert all("\n" not in i.name and "  " not in i.name for i in catalog.items)


def test_every_type_name_maps_to_a_letter():
    for name, code in TYPE_CODES.items():
        assert type_code(name) == code
    assert type_code("Biodata & Situational Judgement") == "B"   # British spelling
    assert type_code("Assessment Exercises") == "E"              # not A
    assert type_code("nonsense") is None


def test_all_eight_letters_present_and_nothing_unmapped(catalog):
    seen = {c for item in catalog.items for c in item.codes}
    assert seen == set("ABCDEKPS"), f"missing letters: {set('ABCDEKPS') - seen}"
    assert [i.name for i in catalog.items if not i.codes] == []


def test_test_type_is_a_comma_separated_string(catalog):
    item = next(i for i in catalog.items if len(i.codes) > 1)
    assert item.test_type == ", ".join(item.codes)
    assert all(part.strip() in TYPE_CODES.values()
               for part in item.test_type.split(","))


def test_urls_and_ids_are_unique(catalog):
    assert len(catalog.urls) == len(catalog.items)
    assert len(catalog.by_id) == len(catalog.items)


@pytest.mark.parametrize("query,expected", [
    ("GSA", "Global Skills Assessment"),
    ("OPQ32r", "Occupational Personality Questionnaire OPQ32r"),
    ("java 8", "Java 8 (New)"),
])
def test_name_lookup_resolves_acronyms_and_products(catalog, query, expected):
    assert expected in [i.name for i in catalog.find_by_name(query)]


def test_acronym_lookup_is_not_a_substring_match(catalog):
    # "gsa" appears inside "Email WritinG SAles"; initials matching must win.
    assert catalog.find_by_name("GSA")[0].name == "Global Skills Assessment"
