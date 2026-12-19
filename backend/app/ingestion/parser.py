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


def _attr(shortcode: str, name: str) -> str:
    """Read name="value" from a shortcode."""
    match = re.search(rf'{name}\s*=\s*"([^"]*)"', shortcode, flags=re.DOTALL)
    return match.group(1) if match else ""


def clean_markdown(text: str, examples_root: Path, version: str = "") -> str:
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

    # Glossary definitions -> supplied prepend text only; full definitions are generated externally
    text = re.sub(
        r"\{\{[%<]\s*glossary_definition\b.*?\}\}",
        lambda m: _attr(m[0], "prepend"),
        text,
        flags=re.DOTALL,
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

    # 7. tabs -> bold tab name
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


def parse_file(path: Path, docs_root: Path, examples_root: Path, version: str) -> Document | None:
    post = frontmatter.load(path)
    if post.metadata.get("headless"):          # include-only files, not real pages
        return None

    text = clean_markdown(post.content, examples_root, version)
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