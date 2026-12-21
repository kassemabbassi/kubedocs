# KubeDocs Copilot: Chunking Module (Part 3)

This branch contains the **chunking module**: the part of the RAG pipeline that
cuts the Kubernetes documentation into small, searchable pieces.

## 1. What is chunking, and why do we need it?

A documentation page can be very long, but a search system works best with
small pieces of text. If we embedded a whole page as one unit, its meaning
would be blurred, and the AI model would receive far too much text.

So we cut every page into **chunks**: small pieces that each cover one idea.
At question time, the system finds the best chunks and gives them to the AI model.

The difficulty is that the Kubernetes docs are full of commands and YAML files.
A command cut in half, or a table split in the middle of a row, is useless.
This module is built to cut the text **without breaking its structure**.

## 2. The main idea: small pieces to search, big pieces to answer

We create two kinds of records:

| Record | Size | Role |
|---|---|---|
| **Child chunk** | about 300 tokens | Small and focused. It is **searched**. |
| **Parent section** | up to about 1,200 tokens | The larger section around a child. It is **given to the AI model**. |

```
Page "Pods"
 ├── Parent: "What is a Pod?" section
 │     ├── child chunk 1  ┐
 │     ├── child chunk 2  ├── these are searched
 │     └── child chunk 3  ┘
 └── Parent: "Pod lifecycle" section
       └── child chunk 4

A question matches child chunk 2  ->  the AI model receives its whole parent section
```

Small chunks give **precise search**. The parent gives the AI model **enough context** to write a good answer.
This technique is called *parent-child* (or small-to-big) retrieval.

## 3. How the module works

```
Cleaned page (Document)
   |  1. split by headings
   v
Sections
   |  2. split into blocks (paragraph, list, table, code)
   v
Blocks
   |  3. pack blocks into chunks, split oversized blocks safely
   v
Child chunks
   |  4. group sections into parents and link every child to its parent
   v
Parents + linked children
   |  5. add metadata, search text and stable IDs
   v
Final records  ->  saved as JSONL files
```

### Step 1: Sections (split by headings)
Each page is cut at its Markdown headings. Every section knows its **heading path**
(for example `Pods > Pod lifecycle > Container states`) and its **web anchor**, so an
answer can link to the exact section of the page.
A `#` line inside a code block is a comment, not a heading, so the code is tracked carefully.

### Step 2: Blocks (units we never cut)
Each section is split into blocks: **paragraphs, lists, tables and code blocks**.
A block is never cut in the middle. An introduction sentence ending with `:`
("Run the following command:") is kept together with the code that follows it.

### Step 3: Child chunks
Blocks are packed together up to about 1,200 characters, never across two sections.
Special cases are handled safely:
- A **big table** is split by rows, and the header row is repeated in every piece.
- A **big list** is split between items.
- A **big code block** is split at natural breaks (YAML document separators, blank lines),
  and each piece gets its own opening and closing code fence.
- **Tiny chunks** are merged into a neighbor, and **empty sections** are dropped.

### Step 4: Parents
A parent is a top-level section (usually a `##` heading) with all its subsections, up to 4,800 characters.
If a section is too big, it is split at the next heading level.
Every child is linked to exactly one parent.

### Step 5: Final records
Each chunk receives:
- a **stable ID** (the same input always gives the same ID),
- its metadata: version, page title, content type, heading path,
- a **citation URL** that points to the exact section,
- a **search text** (`embed_text`): the heading path followed by the text, so that
  a sentence like "The default is 30" is understandable. This is what will be embedded and indexed.

Chunks with almost no content (a label alone) are attached to their neighbor,
and chunks that contain only leftover symbols are removed.

## 4. Fixes made to the parser during this part

Inspecting the chunks revealed two problems in the cleaning step (Part 2), which we fixed:
- **Code inside tabs had no code fence.** YAML comments were mistaken for headings.
  Tabs are now converted into proper labeled code blocks.
- **Glossary definitions were removed**, which left sentences cut in half
  ("etcd is a "). They are now expanded from the Kubernetes glossary files.

## 5. Settings

All values are in `backend/app/config.py`.

| Setting | Value | Meaning |
|---|---|---|
| `CHILD_TARGET_CHARS` | 1200 | Target size of a child chunk |
| `CHILD_MAX_CHARS` | 1800 | Maximum size of a text chunk |
| `MIN_CHILD_CHARS` | 250 | Smaller chunks are merged into a neighbor |
| `CODE_BLOCK_MAX_CHARS` | 3000 | Code is kept whole up to this size |
| `HARD_MAX_CHARS` | 4000 | Absolute limit for any chunk |
| `PARENT_MAX_CHARS` | 4800 | Maximum size of a parent section |
| `OVERLAP_CHARS` | 150 | Overlap, used only if a huge paragraph must be split |

These are starting values. The evaluation step will tune them with real measurements.

## 6. Output

The build writes three files in `data/processed/` (not saved in Git):

| File | Content |
|---|---|
| `children.jsonl` | One child chunk per line (used for search) |
| `parents.jsonl` | One parent section per line (sent to the AI model) |
| `manifest.json` | Counts, settings, checksums of the files, and the Kubernetes docs commits used |

Example of a child chunk (shortened):

```json
{
  "chunk_id": "1.37/tasks/manage-kubernetes-objects/kustomization.md::c29",
  "parent_id": "1.37/tasks/manage-kubernetes-objects/kustomization.md::p9",
  "version": "1.37",
  "title": "Declarative Management of Kubernetes Objects Using Kustomize",
  "content_type": "task",
  "heading_path": ["Declarative Management of Kubernetes Objects Using Kustomize", "What's next"],
  "url": "https://kubernetes.io/docs/tasks/manage-kubernetes-objects/kustomization/#whats-next",
  "text": "* [Kustomize](https://github.com/kubernetes-sigs/kustomize) ...",
  "embed_text": "Declarative Management ... > What's next\n\n* [Kustomize](...) ...",
  "has_code": false
}
```

The build is **safe and reproducible**:
- the data is validated **before** writing, and existing files are never overwritten by a failed build,
- files are written atomically (a crash cannot leave a half-written file),
- the same input always produces identical files (checked with checksums).

## 7. Results

| Item | Count (approximate) |
|---|---|
| Documents (versions 1.36 and 1.37) | 788 |
| Sections | 8,500 |
| Blocks | 27,000 |
| Child chunks | 11,000 |
| Parent sections | 5,500 |

## 8. How to run

From the `backend` folder, with the virtual environment active:

```powershell
python -m pytest                    # run all tests
python build_chunks.py              # build chunks and write the files
python build_chunks.py --verify     # check that the files match a fresh build
python inspect_chunks.py            # print a quality report
```

## 9. Quality checks

The module is verified in two ways:

- **Automated tests** for every stage: headings, code fences, blocks, packing, splitting, parents, IDs, and file writing.
- **Checks on the real data** (`inspect_chunks.py`), where each number must be 0:
  - no chunk above the hard size limit,
  - no unbalanced code fence,
  - no text lost between a page and its chunks,
  - no child without a valid parent, and no parent without a child,
  - no duplicate IDs,
  - every child's text is contained in its parent.

## 10. Files of this part

| File | Role |
|---|---|
| `backend/app/config.py` | Chunking settings and file paths |
| `backend/app/schemas.py` | Data structures: `Document`, `Chunk`, `Parent` |
| `backend/app/ingestion/parser.py` | Page cleaning (fixed in this part) |
| `backend/app/ingestion/chunker.py` | The chunking logic: sections, blocks, chunks, parents, final records |
| `backend/app/ingestion/storage.py` | Reading and writing the JSONL files |
| `backend/app/ingestion/build.py` | Building, validating, and the manifest |
| `backend/build_chunks.py` | Command to build (and verify) the files |
| `backend/inspect_chunks.py` | Quality report on the real data |
| `backend/tests/` | Tests for the parser, chunker, storage, and build |

## 11. Known limitations

- About 14% of chunks are very small (a short section on its own). The heading path and the parent give them context, and the evaluation step will show whether merging them helps.
- Shared boilerplate blocks (`include` shortcodes, such as "you need a cluster") are not kept, so they do not repeat on hundreds of pages.
- HTML tables stay in HTML form.
- Only the `concepts`, `tasks` and `tutorials` sections are processed. The large generated `reference` section is left for later.

## 12. What comes next

**Part 4: indexing.** The chunks will be turned into vectors with `nomic-embed-text`, stored in Qdrant, and a keyword (BM25) index will be built, so that the system can search by meaning and by keywords.