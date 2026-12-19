import re
from collections import Counter

from app.ingestion.loader import load_documents

docs = load_documents()
print(f"{len(docs)} documents loaded\n")
print("by version:     ", dict(Counter(d.version for d in docs)))
print("by content_type:", dict(Counter(d.content_type or "(none)" for d in docs)))
print("total characters:", sum(len(d.text) for d in docs))

missing_content_type = [d.path for d in docs if not d.content_type]
print(f"\ndocs with no content_type: {len(missing_content_type)}")
for path in missing_content_type:
    print(f"  {path}")

shortcode_pattern = re.compile(r"\{\{[%<].*?\}\}", re.DOTALL)
name_pattern = re.compile(r"\{\{[%<]\s*(/)?([A-Za-z0-9_-]+)", re.DOTALL)
leftover_by_name = {}
for doc in docs:
    seen = set()
    for match in shortcode_pattern.finditer(doc.text):
        name_match = name_pattern.match(match.group(0))
        name = name_match.group(2) if name_match else "(unknown)"
        key = name
        entry = leftover_by_name.setdefault(key, {"count": 0, "example": None})
        entry["count"] += 1
        if entry["example"] is None:
            entry["example"] = (doc.doc_id, match.group(0))
        seen.add(key)

leftover = [d.path for d in docs if shortcode_pattern.search(d.text)]
print(f"\ndocs with leftover shortcodes: {len(leftover)}")
for name, entry in sorted(leftover_by_name.items()):
    doc_id, example = entry["example"]
    print(f"{name}: {entry['count']} occurrence(s)")
    print(f"  example file: {doc_id}")
    print(f"  example text: {example[:300]!r}")

sample = next(d for d in docs if d.path.startswith("tasks/") and len(d.text) > 1500)
print("\n--- SAMPLE ---")
print(sample.title, "|", sample.url)
print(sample.text[:1200])