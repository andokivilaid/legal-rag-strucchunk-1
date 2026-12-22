"""
Legal PDF Parser
================
Parses legal PDFs and extracts hierarchical structure.

Supported layouts
-----------------
  Statutes (Indian / Commonwealth):  "167. Title.—content"
      Key: the section number, for example "167" or "41A".
  Orders and Rules (CPC First Schedule):  "ORDER VIII" + "1. Title.—content"
      Key: "O8R1", the notation that data/cpc_evaluation_queries.json uses.
  Schedules, appendices and annexures:  one entry for each block.
      Keys: "SCH1", "APPA", "ANNEXURE".
  EU regulations:  "Article 6" + title + content, and recitals "(47) content".
      Keys: "6" for the article and "R47" for the recital.

Guarantees
----------
  * Section content runs to the next heading and has no length limit.
  * A key is never overwritten. If the source has the same key again (CPC has
    a second Order XI for commercial courts), the later one gets "#2".
  * The arrangement of sections (table of contents) is not parsed as content.

How headings are selected
-------------------------
A line that starts with "6. " can be a heading, a footnote, or a provision
that a State amendment quotes. PDF extraction also joins footnote markers to
numbers ("6." becomes "36."). The parser collects all candidates, then keeps
the longest sequence with increasing numbers.
"""

import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class Section:
    """Represents a section in a legal document."""
    number: str
    title: str
    content: str
    level: int = 1
    parent: Optional[str] = None
    children: List[str] = field(default_factory=list)
    cross_references: List[str] = field(default_factory=list)
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    # Character span in the full document text (heading included)
    char_offset: Optional[int] = None
    char_end: Optional[int] = None


@dataclass
class LegalDocument:
    """Represents a parsed legal document."""
    title: str
    sections: Dict[str, Section]
    chapters: Dict[str, str]
    full_text: str
    page_count: int
    source_path: Optional[str] = None  # [NEW] for LegalBench-RAG file-path matching

    def get_section(self, section_id: str) -> Optional[Section]:
        return self.sections.get(section_id)

    def get_section_content(self, section_id: str, include_title: bool = True) -> str:
        section = self.get_section(section_id)
        if not section:
            return ""
        if include_title:
            return f"Section {section.number}. {section.title}\n\n{section.content}"
        return section.content

    def get_cross_references(self, section_id: str) -> List[Section]:
        section = self.get_section(section_id)
        if not section:
            return []
        return [
            self.sections[ref_id]
            for ref_id in section.cross_references
            if ref_id in self.sections
        ]


class LegalPDFParser:
    """
    Parses legal PDFs and extracts hierarchical structure.

    See the module docstring for the supported layouts and the key format.
    """

    # An amendment marker in front of a heading: "1[", "2[ ", "*["
    _MARK = r'(?:\d{0,2}\*?\[[ \t]*)?'

    # The enacting text starts here. The table of contents comes before it.
    BODY_START_PATTERN = re.compile(r'^An Act to\b', re.MULTILINE)

    CONTAINER_PATTERN = re.compile(
        rf'^{_MARK}(CHAPTER|PART)[ \t]+([IVXL]+[A-H]?)\d?\]?[ \t]*$',
        re.MULTILINE,
    )
    ORDER_PATTERN = re.compile(
        rf'^{_MARK}ORDER[ \t]+([IVXL]+)-?([A-H]?)\d?\]?[ \t]*$', re.MULTILINE,
    )
    BLOCK_PATTERN = re.compile(
        rf'^{_MARK}(?:'
        r'THE[ \t]+(?P<schedule>FIRST|SECOND|THIRD|FOURTH|FIFTH)[ \t]+SCHEDULE\b'
        r'|(?P<appendix>APPENDIX)(?:[ \t]*-?[ \t]*(?P<letter>[A-Z]))?[ \t]*$'
        r'|(?P<annexure>ANNEXURE)[ \t]*$)',
        re.MULTILINE,
    )

    # "167. Title.—content". The title can continue on the next lines.
    SECTION_PATTERN = re.compile(
        rf'^{_MARK}(\d{{1,4}})(-?[A-Z]{{0,2}})\.[ \t]*[—–]?'
        rf'(?=(?:\d{{1,2}})?[A-Z\[“"‘])((?:(?!\n{_MARK}\d+[A-Z]{{0,2}}\.\s)[^—–]){{2,300}}?)'
        r'(?:\s*[—–]+|\.\s*-+(?=\s*[(A-Z])|(?=\s*(?:Rep\.|[Oo]mitted)\s+by))',
        re.MULTILINE,
    )
    # Footnotes that look like headings: "1. Subs. by Act 104 of 1976 ...—"
    FOOTNOTE_TITLE_PATTERN = re.compile(
        r'(?:Subs|Ins|Added|Rep|Cls?|Ss|Omitted|Renumbered|The words?|The figures?|'
        r'The original|Clause|Sub-section|Sub-rule|Explanation|Proviso)\b'
    )

    ARTICLE_PATTERN = re.compile(
        r'^Article[ \t]+(\d+[a-z]?)[ \t]*\n([^\n]+)\n', re.MULTILINE,
    )
    EU_DIVISION_PATTERN = re.compile(
        r'^(?:CHAPTER[ \t]+[IVXL]+|Section[ \t]+\d+)[ \t]*$', re.MULTILINE,
    )
    RECITALS_START_PATTERN = re.compile(r'^Whereas:[ \t]*$', re.MULTILINE)
    RECITALS_END_PATTERN = re.compile(
        r'^HAVE ADOPTED THIS (?:REGULATION|DIRECTIVE|DECISION)', re.MULTILINE,
    )
    RECITAL_PATTERN = re.compile(r'^\((\d{1,3})\)[ \t]+(?=\S)', re.MULTILINE)

    _ORDINALS = {"FIRST": 1, "SECOND": 2, "THIRD": 3, "FOURTH": 4, "FIFTH": 5}

    # Numbers of other laws must not resolve to a section of this document.
    _OTHER_STATUTE = re.compile(
        r'(?:\s*\(\w+\))*\s+of\s+(?:the|that)\s+(?!principal\b)'
        r'[^.;,()]{0,80}?\b(?:Act|Ordinance|Regulation|Penal Code|Constitution)\b'
    )
    _OTHER_EU_LAW = re.compile(
        r'(?:\s*\(\w+\))*\s*(?:TFEU|TEU|of\s+(?:the\s+)?(?:Charter|Treaty|TFEU|TEU|'
        r'(?:Council\s+|Commission\s+)?(?:Implementing\s+)?'
        r'(?:Regulation|Directive|Decision|Framework)))\b'
    )

    def __init__(self):
        self.pdf_library = self._detect_pdf_library()

    def _detect_pdf_library(self) -> str:
        for lib, name in [("pdfplumber", "pdfplumber"), ("fitz", "pymupdf")]:
            try:
                __import__(lib)
                return name
            except ImportError:
                continue
        raise ImportError(
            "No PDF library found. Install pdfplumber: pip install pdfplumber"
        )

    def parse(self, pdf_path) -> LegalDocument:
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Parsing PDF: {pdf_path}")
        pages_text, page_count = self._extract_text(pdf_path)
        full_text = "\n".join(pages_text)
        logger.info(f"Extracted {page_count} pages, {len(full_text):,} characters")

        sections, chapters = self.parse_text(full_text)
        logger.info(f"Found {len(chapters)} chapters")
        logger.info(f"Found {len(sections)} sections")

        title = self._extract_title(full_text)

        return LegalDocument(
            title=title,
            sections=sections,
            chapters=chapters,
            full_text=full_text,
            page_count=page_count,
            source_path=str(pdf_path),
        )

    def _extract_text(self, pdf_path: Path) -> Tuple[List[str], int]:
        if self.pdf_library == "pdfplumber":
            import pdfplumber
            pages = []
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    pages.append(page.extract_text() or "")
            return pages, len(pages)
        else:
            import fitz
            doc = fitz.open(pdf_path)
            pages = [page.get_text() for page in doc]
            n = len(doc)
            doc.close()
            return pages, n

    # ── Structure ─────────────────────────────────────────────────────────────

    def parse_text(self, text: str) -> Tuple[Dict[str, Section], Dict[str, str]]:
        """Parse extracted text. Returns (sections, chapters)."""
        if len(self.ARTICLE_PATTERN.findall(text)) >= 3:
            sections, chapters = self._parse_eu(text)
            self._extract_eu_references(sections)
        else:
            sections, chapters = self._parse_statute(text)
            self._extract_statute_references(sections)
        return sections, chapters

    @staticmethod
    def _add(sections: Dict[str, Section], section: Section) -> None:
        """Add a section and never overwrite one that has the same key."""
        key, n = section.number, 1
        while section.number in sections:
            n += 1
            section.number = f"{key}#{n}"
        sections[section.number] = section

    @staticmethod
    def _clean(text: str) -> str:
        return re.sub(r'\s+', ' ', text).strip()

    @staticmethod
    def _roman_to_int(roman: str) -> int:
        values = {"I": 1, "V": 5, "X": 10, "L": 50}
        total = 0
        for char, following in zip(roman, roman[1:] + " "):
            value = values[char]
            total += -value if values.get(following, 0) > value else value
        return total

    def _heading_title(self, text: str, pos: int) -> str:
        """The title below a CHAPTER, PART or ORDER line."""
        lines = [ln.strip() for ln in text[pos:pos + 400].split("\n")]
        lines = [ln for ln in lines if re.search(r'[A-Za-z]', ln)]
        if not lines or re.match(rf'{self._MARK}\d+[A-Z]?\.', lines[0]):
            return ""
        title = lines[0]
        for line in lines[1:3]:
            if not (title.isupper() and line.isupper()):
                break
            title += " " + line
        return title

    # ── Statutes ──────────────────────────────────────────────────────────────

    def _parse_statute(self, text: str) -> Tuple[Dict[str, Section], Dict[str, str]]:
        body = self.BODY_START_PATTERN.search(text)
        body_start = body.start() if body else 0

        # Regions: the main body, then each Order and each schedule or appendix.
        # Section numbers start again in each region.
        regions = [(body_start, body_start, "main", "", "")]
        for m in self.ORDER_PATTERN.finditer(text, body_start):
            name = m.group(1) + (f"-{m.group(2)}" if m.group(2) else "")
            prefix = f"O{self._roman_to_int(m.group(1))}{m.group(2)}R"
            regions.append((m.start(), m.end(), "order", prefix, f"Order {name}"))
        for m in self.BLOCK_PATTERN.finditer(text, body_start):
            if m.group("schedule"):
                key = f"SCH{self._ORDINALS[m.group('schedule')]}"
                name = f"{m.group('schedule').title()} Schedule"
            elif m.group("appendix"):
                key = f"APP{m.group('letter') or ''}"
                name = f"Appendix {m.group('letter') or ''}".strip()
            else:
                key, name = "ANNEXURE", "Annexure"
            regions.append((m.start(), m.end(), "block", key, name))
        regions.sort()

        sections: Dict[str, Section] = {}
        chapters: Dict[str, str] = {}
        ends = [r[0] for r in regions[1:]] + [len(text)]
        for (start, heading_end, kind, key, name), end in zip(regions, ends):
            if kind == "block":
                content = self._clean(text[heading_end:end]).strip("_ .")
                if content:  # "THE FIRST SCHEDULE" directly before "ORDER I" is empty
                    self._add(sections, Section(
                        number=key, title=name, content=content,
                        char_offset=start, char_end=end,
                    ))
                continue

            containers = []
            if kind == "order":
                chapters.setdefault(name, self._heading_title(text, heading_end))
            else:
                for m in self.CONTAINER_PATTERN.finditer(text, start, end):
                    # CHAPTER keeps the plain numeral as its key
                    label = m.group(2) if m.group(1) == "CHAPTER" else f"Part {m.group(2)}"
                    containers.append((m.start(), label))
                    chapters.setdefault(label, self._heading_title(text, m.end()))

            for sec in self._numbered_sections(text, heading_end, end, containers):
                sec.number = key + sec.number
                if kind == "order":
                    sec.parent = name
                self._add(sections, sec)
        return sections, chapters

    def _numbered_sections(
        self, text: str, start: int, end: int, containers: List[Tuple[int, str]],
    ) -> List[Section]:
        """Find the numbered provisions in text[start:end]."""
        candidates = []
        for m in self.SECTION_PATTERN.finditer(text, start, end):
            digits, suffix, title = m.group(1), m.group(2).strip("-"), m.group(3)
            if self.FOOTNOTE_TITLE_PATTERN.match(title):
                continue
            readings = [((int(digits), suffix), 1.0)]
            # "36." can be footnote marker 3 + rule 6
            for cut in range(1, min(len(digits), 3)):
                if digits[cut] != "0":
                    readings.append(((int(digits[cut:]), suffix), 0.9))
            candidates.append((m, readings))

        headings = self._increasing_sequence(candidates)
        found = []
        for i, (m, (number, suffix)) in enumerate(headings):
            stop = headings[i + 1][0].start() if i + 1 < len(headings) else end
            # A CHAPTER or PART heading just before the next section is not content
            for pos, _ in containers:
                if m.end() < pos < stop and stop - pos < 400:
                    stop = pos
                    break
            parent = None
            for pos, label in containers:
                if pos < m.start():
                    parent = label
            found.append(Section(
                number=f"{number}{suffix}",
                title=self._clean(re.sub(r'\d{0,2}\*?\[|\]', '', m.group(3))).strip(" ."),
                content=self._clean(text[m.end():stop]),
                parent=parent,
                char_offset=m.start(),
                char_end=stop,
            ))
        return found

    @staticmethod
    def _increasing_sequence(candidates):
        """
        Keep the best sequence of headings with strictly increasing numbers.

        Each candidate is (match, [(number, weight), ...]). The score is the sum
        of the weights. Small gaps win a tie, then the earliest heading wins.
        """
        nodes = []  # (match, number, score, previous node)
        for index, (match, readings) in enumerate(candidates):
            new = []
            for number, weight in readings:
                best, previous = weight - 0.0001 * number[0], None
                for j, (other, other_number, score, _) in enumerate(nodes):
                    if other_number < number:
                        gap = number[0] - other_number[0]
                        total = score + weight - 0.0001 * gap
                        if total > best + 1e-9:
                            best, previous = total, j
                new.append((match, number, best, previous))
            nodes.extend(new)
        if not nodes:
            return []
        i = max(range(len(nodes)), key=lambda k: (round(nodes[k][2], 6), -k))
        chain = []
        while i is not None:
            match, number, _, previous = nodes[i]
            chain.append((match, number))
            i = previous
        return chain[::-1]

    # ── EU regulations ────────────────────────────────────────────────────────

    def _parse_eu(self, text: str) -> Tuple[Dict[str, Section], Dict[str, str]]:
        sections: Dict[str, Section] = {}
        chapters: Dict[str, str] = {}

        recitals_end = self.RECITALS_END_PATTERN.search(text)
        body_start = recitals_end.start() if recitals_end else 0
        recitals = self.RECITALS_START_PATTERN.search(text)
        if recitals and recitals.end() < body_start:
            for sec in self._recitals(text, recitals.end(), body_start):
                self._add(sections, sec)

        containers = []
        for m in self.CONTAINER_PATTERN.finditer(text, body_start):
            containers.append((m.start(), m.group(2)))
            chapters.setdefault(m.group(2), self._heading_title(text, m.end()))

        articles = list(self.ARTICLE_PATTERN.finditer(text, body_start))
        divisions = [m.start() for m in self.EU_DIVISION_PATTERN.finditer(text, body_start)]
        for i, m in enumerate(articles):
            stop = articles[i + 1].start() if i + 1 < len(articles) else len(text)
            stop = min([stop] + [d for d in divisions if m.end() <= d < stop])
            parent = None
            for pos, label in containers:
                if pos < m.start():
                    parent = label
            self._add(sections, Section(
                number=m.group(1),
                title=m.group(2).strip(),
                content=self._clean(text[m.end():stop]),
                parent=parent,
                char_offset=m.start(),
                char_end=stop,
            ))
        return sections, chapters

    def _recitals(self, text: str, start: int, end: int) -> List[Section]:
        """
        Recitals and footnotes both start with "(1) ". Recital numbers increase
        by 1 from the start to the end. Footnote numbers start again on each
        page, below the last recital of that page.
        """
        markers = [(m, int(m.group(1))) for m in self.RECITAL_PATTERN.finditer(text, start, end)]
        found: List[Section] = []
        chain = []
        expected, i = 1, 0
        while i < len(markers):
            m, number = markers[i]
            if number == 1 and chain:
                # Footnote block: skip "(1)", "(2)", ... in sequence
                note = 1
                while i < len(markers) and markers[i][1] == note:
                    note += 1
                    i += 1
                    # The next recital can have the number that a next footnote would
                    if (i < len(markers) and markers[i][1] == expected == note
                            and not any(n == expected for _, n in markers[i + 1:])):
                        break
                continue
            if number == expected:
                chain.append(m)
                expected += 1
            i += 1
        for i, m in enumerate(chain):
            stop = chain[i + 1].start() if i + 1 < len(chain) else end
            found.append(Section(
                number=f"R{i + 1}",
                title=f"Recital {i + 1}",
                content=self._clean(text[m.end():stop]),
                char_offset=m.start(),
                char_end=stop,
            ))
        return found

    # ── Cross-references ──────────────────────────────────────────────────────
    # Each function stores the keys of the referenced sections, in text order.

    @staticmethod
    def _store_references(section: Section, refs: List[Tuple[int, str]],
                          sections: Dict[str, Section]) -> None:
        keys = [key for _, key in sorted(refs)]
        section.cross_references = [
            key for key in dict.fromkeys(keys)
            if key in sections and key != section.number
        ]

    def _extract_statute_references(self, sections: Dict[str, Section]) -> None:
        number = r'(\d+[A-Z]{0,2})\b'
        order = r'Order\s+([IVXL]+)(?:-?([A-H]))?\b'
        section_ref = re.compile(rf'\bsections?\s+{number}', re.IGNORECASE)
        order_rule = re.compile(rf'{order},?\s+rules?\s+{number}', re.IGNORECASE)
        rule_of_order = re.compile(rf'\brules?\s+{number}\s+of\s+{order}', re.IGNORECASE)
        rule_ref = re.compile(rf'\brules?\s+{number}(?!\s+of\s+Order)', re.IGNORECASE)

        def key(roman, suffix, rule):
            return f"O{self._roman_to_int(roman.upper())}{(suffix or '').upper()}R{rule.upper()}"

        for section in sections.values():
            text, refs, used = section.content, [], []
            for m in section_ref.finditer(text):
                if not self._OTHER_STATUTE.match(text, m.end()):
                    refs.append((m.start(), m.group(1).upper()))
            for m in order_rule.finditer(text):
                refs.append((m.start(), key(m.group(1), m.group(2), m.group(3))))
                used.append(m.span())
            for m in rule_of_order.finditer(text):
                refs.append((m.start(), key(m.group(2), m.group(3), m.group(1))))
                used.append(m.span())
            # "rule 5" alone means rule 5 of the same Order
            own_order = re.match(r'O\d+[A-H]?R', section.number)
            if own_order:
                for m in rule_ref.finditer(text):
                    if not any(a <= m.start() < b for a, b in used):
                        refs.append((m.start(), own_order.group(0) + m.group(1).upper()))
            self._store_references(section, refs, sections)

    def _extract_eu_references(self, sections: Dict[str, Section]) -> None:
        article = re.compile(r'\bArticles?\s+(\d+[a-z]?)\b')
        recital = re.compile(r'\b[Rr]ecitals?\s+(\d+)\b')
        for section in sections.values():
            text = section.content
            refs = [
                (m.start(), m.group(1)) for m in article.finditer(text)
                if not self._OTHER_EU_LAW.match(text, m.end())
            ]
            refs += [(m.start(), f"R{m.group(1)}") for m in recital.finditer(text)]
            self._store_references(section, refs, sections)

    def _extract_title(self, text: str) -> str:
        for pattern in [
            r'^THE\s+([A-Z][A-Z\s,]+(?:ACT|CODE|RULES))',
            r'^([A-Z][A-Z\s,]+(?:ACT|CODE|RULES))',
        ]:
            m = re.search(pattern, text, re.MULTILINE)
            if m:
                return m.group(1).strip()
        return "Legal Document"
