from app.ingestion.chunker import clean_heading, slugify, split_into_sections
from app.schemas import Document


def make_document(text: str, title: str = "Page title") -> Document:
    """Create a small document fixture for section tests."""
    return Document(
        doc_id="1.37/concepts/example.md",
        version="1.37",
        title=title,
        content_type="concept",
        path="concepts/example.md",
        url="https://kubernetes.io/docs/concepts/example/",
        text=text,
    )


def test_splits_headings_with_levels_titles_and_bodies() -> None:
    """Split headings at different levels into their own sections."""
    doc = make_document("# First\nOne.\n\n## Second\nTwo.\n\n### Third\nThree.")

    sections = split_into_sections(doc)

    assert [(s.level, s.title, s.body) for s in sections] == [
        (1, "First", "One."),
        (2, "Second", "Two."),
        (3, "Third", "Three."),
    ]


def test_hash_comment_inside_backtick_fence_is_not_heading() -> None:
    """Keep hash comments inside backtick fences in the section body."""
    doc = make_document("```bash\n# comment\n```\n\n# Real heading\nText.")

    sections = split_into_sections(doc)

    assert [section.level for section in sections] == [0, 1]
    assert sections[1].title == "Real heading"
    assert "# comment" in sections[0].body


def test_tilde_and_long_backtick_fences_are_respected() -> None:
    """Respect tilde fences and longer backtick fence delimiters."""
    doc = make_document(
        "~~~bash\n# tilde comment\n~~~\n\n"
        "````text\n```\n# still code\n````\n\n# Real heading\nText."
    )

    sections = split_into_sections(doc)

    assert [section.title for section in sections] == ["Page title", "Real heading"]
    assert "# tilde comment" in sections[0].body
    assert "# still code" in sections[0].body


def test_indented_fence_inside_list_is_respected() -> None:
    """Recognize indented code fences inside list items."""
    doc = make_document("- item\n  ```bash\n  # comment\n  ```\n\n# Heading\nText.")

    sections = split_into_sections(doc)

    assert [section.level for section in sections] == [0, 1]
    assert sections[1].title == "Heading"
    assert "# comment" in sections[0].body


def test_introduction_is_kept_only_when_nonblank() -> None:
    """Keep nonblank introduction text and omit an empty introduction."""
    with_intro = split_into_sections(make_document("Intro text.\n\n# Heading\nBody."))
    without_intro = split_into_sections(make_document("# Heading\nBody."))

    assert (with_intro[0].level, with_intro[0].title, with_intro[0].body) == (
        0,
        "Page title",
        "Intro text.",
    )
    assert [section.level for section in without_intro] == [1]


def test_heading_path_handles_skipped_levels_and_returning_up() -> None:
    """Build heading paths correctly when levels are skipped or reduced."""
    doc = make_document("# One\n## Two\n#### Four\n### Three\nText.")

    sections = split_into_sections(doc)

    assert [section.heading_path for section in sections] == [
        ["Page title", "One"],
        ["Page title", "One", "Two"],
        ["Page title", "One", "Two", "Four"],
        ["Page title", "One", "Two", "Three"],
    ]


def test_duplicate_headings_get_unique_anchors() -> None:
    """Assign unique suffixes to duplicate heading anchors."""
    doc = make_document("## What is\nA.\n\n## What is\nB.")

    sections = split_into_sections(doc)

    assert [section.anchor for section in sections] == ["what-is", "what-is-1"]


def test_heading_cleaning_and_slug_examples() -> None:
    """Clean heading markup and generate expected slugs and IDs."""
    assert slugify("What's next") == "whats-next"
    assert slugify("Using kubectl with Pods") == "using-kubectl-with-pods"
    assert clean_heading("Using `kubectl` with [Pods](https://example.test)") == (
        "Using kubectl with Pods",
        None,
    )
    assert clean_heading("The `pod_name` *field* ###") == ("The pod_name field", None)
    assert clean_heading("My [heading](url) {#my-id}") == ("My heading", "my-id")

    section = split_into_sections(make_document("## My [heading](url) {#my-id}\nBody."))[0]
    assert section.anchor == "my-id"


def test_empty_heading_section_is_kept() -> None:
    """Retain a heading section even when it has no body."""
    doc = make_document("# Empty\n\n## Has body\nText.")

    sections = split_into_sections(doc)

    assert [(section.title, section.body) for section in sections] == [
        ("Empty", ""),
        ("Has body", "Text."),
    ]


def test_sections_rebuild_all_nonblank_source_lines() -> None:
    """Preserve all nonblank source lines when rebuilding sections."""
    text = (
        "Introduction.\n\n"
        "# Heading one\n\n"
        "Paragraph one.\n"
        "```bash\n# code comment\n```\n\n"
        "## Heading two ###\n"
        "Last line."
    )
    sections = split_into_sections(make_document(text))
    rebuilt = []
    for section in sections:
        if section.level:
            rebuilt.append("#" * section.level + " " + section.heading)
        if section.body:
            rebuilt.append(section.body)

    nonblank_source = [line for line in text.splitlines() if line.strip()]
    nonblank_rebuilt = [
        line for part in rebuilt for line in part.splitlines() if line.strip()
    ]
    assert nonblank_rebuilt == nonblank_source


def test_unclosed_fence_keeps_rest_of_page_as_body() -> None:
    """Treat the rest of the document as code when a fence is unclosed."""
    doc = make_document("# Heading\n```bash\n# still code")

    sections = split_into_sections(doc)

    assert len(sections) == 1
    assert sections[0].title == "Heading"
    assert "# still code" in sections[0].body
