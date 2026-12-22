"""
Text coverage and structure tests for LegalPDFParser.

Run from the repository root:  python -m pytest tests
The PDF tests read the three source documents in data/.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunkers.strucchunk import StrucChunker  # noqa: E402
from src.parsers.pdf_parser import LegalPDFParser  # noqa: E402

DATA = ROOT / "data"
PDFS = {
    "crpc": "the_code_of_criminal_procedure_1973.pdf",
    "cpc": "the_code_of_civil_procedure_1908.pdf",
    "gdpr": "gdpr_2016_679.pdf",
}
# These IDs are in the query files, but the source documents do not have them:
# 228A is a section of the Indian Penal Code, and Order XVIII stops at rule 19.
NOT_IN_SOURCE = {"crpc": {"228A"}, "cpc": {"O18R20"}, "gdpr": set()}


@pytest.fixture(scope="session")
def documents():
    parser = LegalPDFParser()
    return {name: parser.parse(DATA / pdf) for name, pdf in PDFS.items()}


def squeeze(text):
    return re.sub(r"\s+", "", text)


def body_start(name, text):
    if name == "gdpr":
        return text.index("\nWhereas:")
    return LegalPDFParser.BODY_START_PATTERN.search(text).start()


def contents_list(text):
    """Read the section and rule keys from the arrangement of sections."""
    prefix, keys = "", []
    for line in text[:LegalPDFParser.BODY_START_PATTERN.search(text).start()].split("\n"):
        order = re.match(r"\W*ORDER\s+([IVXL]+)-?([A-H]?)\W*$", line)
        if order:
            number = LegalPDFParser._roman_to_int(order.group(1))
            prefix = f"O{number}{order.group(2)}R"
        elif re.match(r"APPENDIX|THE (FIRST|SECOND) SCHEDULE\.", line):
            break
        else:
            entry = re.match(r"(\d+[A-Z]{0,2})\.\s+\S", line)
            if entry:
                keys.append(prefix + entry.group(1))
    return keys


# ── Full documents ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", PDFS)
def test_sections_cover_the_body_text(documents, name):
    """Compare characters of stored content, not only spans, with the source."""
    doc = documents[name]
    body = squeeze(doc.full_text[body_start(name, doc.full_text):])
    stored = sum(len(squeeze(s.title + s.content)) for s in doc.sections.values())
    assert 0.97 <= stored / len(body) <= 1.01


@pytest.mark.parametrize("name", PDFS)
def test_section_spans_do_not_overlap(documents, name):
    spans = sorted((s.char_offset, s.char_end) for s in documents[name].sections.values())
    assert all(start < end for start, end in spans)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


@pytest.mark.parametrize("name", PDFS)
def test_content_is_complete_inside_each_span(documents, name):
    doc = documents[name]
    for section in doc.sections.values():
        source = squeeze(doc.full_text[section.char_offset:section.char_end])
        # Placeholder lines ("____", "....") at the ends of a block are removed
        assert squeeze(section.content) in source
        assert source.rstrip("_.").endswith(squeeze(section.content)[-40:].rstrip("_."))


@pytest.mark.parametrize("name", ["crpc", "cpc"])
def test_every_entry_of_the_contents_list_is_found(documents, name):
    doc = documents[name]
    expected = contents_list(doc.full_text)
    assert len(expected) == {"crpc": 532, "cpc": 871}[name]
    assert [key for key in expected if key not in doc.sections] == []


@pytest.mark.parametrize("name", PDFS)
def test_expected_sections_of_the_queries_exist(documents, name):
    queries = json.loads((DATA / f"{name}_evaluation_queries.json").read_text("utf-8"))["queries"]
    expected = {key for query in queries for key in query["expected_sections"]}
    assert expected - set(documents[name].sections) == NOT_IN_SOURCE[name]


def test_gdpr_has_all_articles_and_recitals(documents):
    keys = list(documents["gdpr"].sections)
    assert keys == [f"R{n}" for n in range(1, 174)] + [str(n) for n in range(1, 100)]
    # Footnote (4) comes before recital 4 in the text
    recital = documents["gdpr"].sections["R4"].content
    assert recital.startswith("The processing of personal data should be designed")


def test_known_sections_keep_their_last_words(documents):
    crpc, cpc = documents["crpc"].sections, documents["cpc"].sections
    assert "shall be arrested except under a warrant or order of a Magistrate" in crpc["41"].content
    assert "secure the ends of justice" in crpc["482"].content
    assert "present a written statement of his defence" in cpc["O8R1"].content
    assert cpc["8"].title == "Presidency Small Cause Courts"
    assert cpc["O8R1"].parent == "Order VIII"
    assert max(len(s.content) for s in documents["gdpr"].sections.values()) > 5000


def test_second_order_xi_does_not_overwrite_the_first(documents):
    cpc = documents["cpc"].sections
    assert cpc["O11R1"].title == "Discovery by interrogatories"
    assert cpc["O11R1#2"].title == "Disclosure and discovery of documents"


@pytest.mark.parametrize("name", PDFS)
def test_chunks_keep_the_section_text(documents, name):
    """The chunker must pass on the text that the parser now supplies."""
    doc = documents[name]
    chunks = StrucChunker().chunk(doc)
    by_section = {}
    for chunk in chunks:
        by_section.setdefault(chunk["section_id"], []).append(chunk["text"])
    assert set(by_section) == set(doc.sections)
    for key, section in doc.sections.items():
        text = squeeze("".join(by_section[key]))
        words = section.content.split()
        for i in range(0, len(words), 200):
            assert words[i] in text
        assert squeeze(section.content)[-30:] in text


# ── Small examples ────────────────────────────────────────────────────────────

STATUTE = """THE EXAMPLE CODE
ARRANGEMENT OF SECTIONS
1. Short title.
2. Definitions.
An Act to give an example.
CHAPTER I
PRELIMINARY
1. Short title.—This Act is the Example Code,
and it continues on a second line.
1. Subs. by Act 2 of 1950, s. 3, for “old words”—see note.
2. Definitions.—(1) See section 3 and section 5 of the Other Matters Act, 1900.
CHAPTER II
POWERS
1[3. Powers of the Court.—The Court has powers.]
THE FIRST SCHEDULE
ORDER I
PARTIES
1. Who may be joined.—All persons. See rule 2.
32. Separate trials.—The Court may order them under section 3.
3. Costs.—See rule 1 of Order II and Order II, rule 2.
ORDER II
FRAME OF SUIT
1. Frame.—Each suit.
2. Whole claim.—See rule 1.
"""


def test_statute_example():
    sections, chapters = LegalPDFParser().parse_text(STATUTE)
    assert list(sections) == ["1", "2", "3", "O1R1", "O1R2", "O1R3", "O2R1", "O2R2"]
    assert sections["1"].content.startswith(
        "This Act is the Example Code, and it continues on a second line."
    )
    assert "POWERS" not in sections["2"].content
    assert chapters["II"] == "POWERS"
    assert (sections["2"].parent, sections["3"].parent) == ("I", "II")
    assert sections["O2R1"].parent == "Order II"


def test_references_resolve_in_the_correct_order():
    sections, _ = LegalPDFParser().parse_text(STATUTE)
    assert sections["2"].cross_references == ["3"]  # not section 5 of another Act
    assert sections["O1R1"].cross_references == ["O1R2"]
    assert sections["O1R2"].cross_references == ["3"]
    assert sections["O1R3"].cross_references == ["O2R1", "O2R2"]
    assert sections["O2R2"].cross_references == ["O2R1"]
