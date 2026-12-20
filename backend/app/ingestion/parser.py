"""Turns one raw Hugo Markdown file into a clean Document."""
import re
from pathlib import Path

import frontmatter

from app.config import DOC_BASE_URLS, MIN_CHARS
from app.schemas import Document

HEADINGS = {
    "prerequisites": "Before you begin",
    "whatsnext": "What's next",
    "objectives": "Objectives",
    "cleanup": "Cleaning up",
}
LANGUAGES = {".yaml": "yaml", ".yml": "yaml", ".json": "json", ".sh": "bash", ".go": "go"}
SHORTCODE = r"\{\{[%<].*?\}\}"
TAB_BLOCK_RE = re.compile(
    r"(?P<opening>\{\{[%<]\s*tab\b.*?[%>]\}\})"
    r"(?P<content>.*?)\{\{[%<]\s*/tab\s*[%>]\}\}",
    re.DOTALL,
)
HIGHLIGHT_BLOCK_RE = re.compile(
    r"(?P<opening>\{\{[%<]\s*highlight\b.*?[%>]\}\})"
    r"(?P<content>.*?)\{\{[%<]\s*/highlight\s*[%>]\}\}",
    re.DOTALL,
)
HIGHLIGHT_LANGUAGE_RE = re.compile(
    r"\{\{[%<]\s*highlight\s+([^\s%>]+)",
)
GLOSSARY_DEFINITION_RE = re.compile(
    r"\{\{[%<]\s*glossary_definition\b.*?[%>]\}\}",
    re.DOTALL,
)
BACKTICK_RUN_RE = re.compile(r"`+")
DEFINITION_WORD_RE = re.compile(r"\w+")


def _attr(shortcode: str, name: str) -> str:
    """Read name="value" from a shortcode."""
    match = re.search(rf'{name}\s*=\s*"([^"]*)"', shortcode, flags=re.DOTALL)
    return match.group(1) if match else ""


def _strip_blank_edges(text: str) -> str:
    """Remove only blank lines at the edges of code content."""
    lines = text.splitlines()
    start = 0
    end = len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return "\n".join(lines[start:end])


def _fenced_code(content: str, language: str) -> str:
    """Render code with a fence longer than every backtick run inside it."""
    code = _strip_blank_edges(content)
    longest_run = max(
        (len(match.group()) for match in BACKTICK_RUN_RE.finditer(code)),
        default=0,
    )
    fence = "`" * max(3, longest_run + 1)
    return f"{fence}{language}\n{code}\n{fence}"


def _lower_definition_start(definition: str) -> str:
    """Lowercase the first letter unless the first word contains an acronym."""
    word_match = DEFINITION_WORD_RE.search(definition)
    if not word_match:
        return definition
    word_letters = [
        character for character in word_match.group() if character.isalpha()
    ]
    if any(character.isupper() for character in word_letters[1:]):
        return definition
    index = next(
        (index for index, character in enumerate(definition) if character.isalpha()),
        None,
    )
    if index is None:
        return definition
    return definition[:index] + definition[index].lower() + definition[index + 1:]


def _glossary_definition(
    shortcode: str,
    examples_root: Path,
    version: str,
    glossary_root: Path | None,
) -> str:
    """Resolve a glossary definition or retain its supplied prepend text."""
    prepend = _attr(shortcode, "prepend")
    term_id = _attr(shortcode, "term_id")
    if glossary_root is None or not term_id:
        return prepend
    glossary_path = glossary_root / f"{term_id}.md"
    if not glossary_path.is_file():
        return prepend

    post = frontmatter.load(glossary_path)
    if _attr(shortcode, "length") == "all":
        definition = clean_markdown(
            post.content,
            examples_root,
            version,
            glossary_root,
        )
    else:
        definition = str(post.metadata.get("short_description") or "").strip()
    if prepend:
        definition = _lower_definition_start(definition)
        if definition and not prepend[-1].isspace() and not definition[0].isspace():
            return f"{prepend} {definition}"
    return prepend + definition


def clean_markdown(
    text: str,
    examples_root: Path,
    version: str = "",
    glossary_root: Path | None = None,
) -> str:
    # 1. HTML comments
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)

    # 2. {{% heading "prerequisites" %}} -> readable heading
    text = re.sub(
        r'\{\{[%<]\s*heading\s+"([^"]+)"\s*[%>]\}\}',
        lambda m: HEADINGS.get(m[1], m[1].capitalize()),
        text,
        flags=re.DOTALL,
    )

    # 3. {{% code_sample file="..." %}} -> insert the example file as a code block
    def include_code(match: re.Match) -> str:
        shortcode = match.group(0)
        path = examples_root / _attr(shortcode, "file")
        if not path.is_file():
            return ""
        language = _attr(shortcode, "language") or LANGUAGES.get(path.suffix, "")
        code = path.read_text(encoding="utf-8").strip()
        return f"```{language}\n{code}\n```"

    text = re.sub(r"\{\{[%<]\s*(?:code_sample|codenew)\b.*?\}\}", include_code, text, flags=re.DOTALL)

    # 4. feature-state -> sentence
    text = re.sub(
        r"\{\{[%<]\s*feature-state\b.*?\}\}",
        lambda m: (
            f"Feature gate: {_attr(m[0], 'feature_gate_name')}"
            if _attr(m[0], "feature_gate_name")
            else (
                f"Feature state: {_attr(m[0], 'state')}"
                + (
                    f" (Kubernetes {_attr(m[0], 'for_k8s_version')})"
                    if _attr(m[0], "for_k8s_version")
                    else ""
                )
            )
        ),
        text,
        flags=re.DOTALL,
    )

    # 5. glossary tooltips -> visible text only
    text = re.sub(
        r"\{\{[%<]\s*glossary_tooltip\b.*?\}\}",
        lambda m: _attr(m[0], "text") or _attr(m[0], "term_id"),
        text,
        flags=re.DOTALL,
    )

    # Glossary definitions -> their local short or full definition
    text = re.sub(
        GLOSSARY_DEFINITION_RE,
        lambda match: _glossary_definition(
            match[0],
            examples_root,
            version,
            glossary_root,
        ),
        text,
    )

    # Figures -> useful alt text or caption
    text = re.sub(
        r"\{\{[%<]\s*figure\b.*?\}\}",
        lambda m: (
            _attr(m[0], "caption")
            or _attr(m[0], "title")
            or _attr(m[0], "alt")
        ),
        text,
        flags=re.DOTALL,
    )

    # Mermaid diagrams -> retain the diagram source as a code block
    text = re.sub(
        r"\{\{[%<]\s*mermaid\s*[%>]\}\}(.*?)\{\{[%<]\s*/mermaid\s*[%>]\}\}",
        lambda m: f"```mermaid\n{m[1].strip()}\n```",
        text,
        flags=re.DOTALL,
    )

    # Parameter macros -> the documentation version
    text = re.sub(
        r"\{\{[%<]\s*param\s+\"([^\"]+)\"\s*[%>]\}\}",
        lambda m: version if m[1] == "version" and version else "",
        text,
        flags=re.DOTALL,
    )

    # Version skew macros
    def replace_skew(match: re.Match) -> str:
        shortcode = match.group(0)
        if "currentVersionAddMinor" in shortcode:
            match_minor = re.search(r"currentVersionAddMinor\s+([+-]?\d+)", shortcode)
            if version and match_minor:
                major, minor = version.split(".", 1)
                return f"{major}.{int(minor) + int(match_minor.group(1))}"
        if "currentVersion" in shortcode and version:
            return version
        return ""

    text = re.sub(
        r"\{\{[%<]\s*skew\b.*?\}\}",
        replace_skew,
        text,
        flags=re.DOTALL,
    )

    # 6. callouts -> "**Note:**"
    text = re.sub(
        r"\{\{[%<]\s*(note|warning|caution|tip)\s*[%>]\}\}",
        lambda m: f"**{m[1].capitalize()}:**",
        text,
        flags=re.DOTALL,
    )

    # 7. code tabs and highlight shortcodes -> fenced code blocks
    def replace_code_tab(match: re.Match[str]) -> str:
        opening = match.group("opening")
        language = _attr(opening, "codelang")
        if not language:
            return match.group(0)
        code = _fenced_code(match.group("content"), language)
        name = _attr(opening, "name")
        return f"**{name}**\n\n{code}" if name else code

    text = TAB_BLOCK_RE.sub(replace_code_tab, text)

    def replace_highlight(match: re.Match[str]) -> str:
        language_match = HIGHLIGHT_LANGUAGE_RE.match(match.group("opening"))
        if not language_match:
            return match.group(0)
        return f"\n\n{_fenced_code(match.group('content'), language_match.group(1))}\n\n"

    text = HIGHLIGHT_BLOCK_RE.sub(replace_highlight, text)

    # Tabs without codelang retain the existing bold-label behavior.
    text = re.sub(
        r"\{\{[%<]\s*tab\b.*?\}\}",
        lambda m: f"**{_attr(m[0], 'name')}**" if _attr(m[0], "name") else "",
        text,
        flags=re.DOTALL,
    )

    # Tutorial module cards -> their visible titles
    text = re.sub(
        r"\{\{[%<]\s*tutorials/modules?\b.*?\}\}",
        lambda m: _attr(m[0], "title"),
        text,
        flags=re.DOTALL,
    )

    # 8. any other shortcode (closing tags, includes, alert wrappers, ...)
    text = re.sub(SHORTCODE, "", text, flags=re.DOTALL)

    # 9. tidy blank lines
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def build_url(version: str, rel_path: Path) -> str:
    parts = list(rel_path.with_suffix("").parts)
    if parts[-1] in ("_index", "index"):
        parts.pop()
    return f"{DOC_BASE_URLS[version]}/docs/{'/'.join(parts)}/"


def parse_file(
    path: Path,
    docs_root: Path,
    examples_root: Path,
    version: str,
    glossary_root: Path | None = None,
) -> Document | None:
    post = frontmatter.load(path)
    if post.metadata.get("headless"):          # include-only files, not real pages
        return None

    text = clean_markdown(
        post.content,
        examples_root,
        version,
        glossary_root,
    )
    if len(text) < MIN_CHARS:
        return None

    rel = path.relative_to(docs_root)
    content_type = str(post.metadata.get("content_type") or "")
    if not content_type and path.name == "_index.md":
        content_type = "index"
    return Document(
        doc_id=f"{version}/{rel.as_posix()}",
        version=version,
        title=str(post.metadata.get("title") or rel.stem),
        content_type=content_type,
        path=rel.as_posix(),
        url=build_url(version, rel),
        text=text,
    )