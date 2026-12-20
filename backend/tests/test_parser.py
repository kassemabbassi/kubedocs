from app.ingestion.parser import clean_markdown, parse_file


def test_clean_markdown(tmp_path):
    (tmp_path / "pods").mkdir()
    (tmp_path / "pods" / "simple-pod.yaml").write_text("apiVersion: v1\nkind: Pod")

    raw = """<!-- overview -->
## {{% heading "prerequisites" %}}
{{< note >}}
Use {{< glossary_tooltip text="Pods" term_id="pod" >}} carefully.
{{< /note >}}
{{% code_sample file="pods/simple-pod.yaml" %}}
{{< feature-state for_k8s_version="v1.20" state="stable" >}}
"""
    out = clean_markdown(raw, tmp_path)

    assert "{{" not in out
    assert "overview" not in out
    assert "## Before you begin" in out
    assert "**Note:**" in out
    assert "Use Pods carefully." in out
    assert "```yaml\napiVersion: v1\nkind: Pod\n```" in out
    assert "Feature state: stable (Kubernetes v1.20)" in out


def test_feature_gate_name_across_one_line(tmp_path):
    raw = '{{< feature-state\nfeature_gate_name="ReduceDefaultCrashLoopBackOffDecay" >}}'

    out = clean_markdown(raw, tmp_path)

    assert out == "Feature gate: ReduceDefaultCrashLoopBackOffDecay"


def test_figure_keeps_caption_across_lines(tmp_path):
    raw = """{{< figure src="/diagram.png"
    alt="A diagram"
    caption="Kubernetes extension points" >}}"""

    out = clean_markdown(raw, tmp_path)

    assert out == "Kubernetes extension points"


def test_figure_falls_back_to_alt_text(tmp_path):
    raw = '{{< figure src="/diagram.png" alt="Architecture diagram" >}}'

    out = clean_markdown(raw, tmp_path)

    assert out == "Architecture diagram"


def test_multiline_glossary_tooltip_uses_visible_text(tmp_path):
    raw = '{{< glossary_tooltip text="API Server"\nterm_id="kube-apiserver" >}}'

    out = clean_markdown(raw, tmp_path)

    assert out == "API Server"


def test_glossary_definition_uses_prepend_text(tmp_path):
    raw = '{{<glossary_definition prepend="In Kubernetes, a Secret is an object that"\nterm_id="secret" length="all">}}'

    out = clean_markdown(raw, tmp_path)

    assert out == "In Kubernetes, a Secret is an object that"


def test_codelang_tab_becomes_fenced_yaml_without_changing_indentation(tmp_path):
    raw = """{{% tab codelang="yaml"
name="Linux node" %}}

  apiVersion: v1
    metadata:
      name: example
  # comment

{{% /tab %}}"""

    out = clean_markdown(raw, tmp_path)

    assert out == (
        "**Linux node**\n\n"
        "```yaml\n"
        "  apiVersion: v1\n"
        "    metadata:\n"
        "      name: example\n"
        "  # comment\n"
        "```"
    )
    assert "{{" not in out


def test_codelang_tab_uses_a_longer_fence_than_its_backticks(tmp_path):
    raw = '{{< tab name="Shell" codelang="bash" >}}\necho "```"\n{{< /tab >}}'

    out = clean_markdown(raw, tmp_path)

    assert out == '**Shell**\n\n````bash\necho "```"\n````'
    assert "{{" not in out


def test_tab_without_codelang_keeps_its_existing_behavior(tmp_path):
    raw = '{{< tab name="Plain" >}}\n\nPlain text.\n{{< /tab >}}'

    out = clean_markdown(raw, tmp_path)

    assert out == "**Plain**\n\nPlain text."
    assert "{{" not in out


def test_highlight_shortcode_becomes_a_fenced_code_block(tmp_path):
    raw = 'A query: {{< highlight promql "hl_inline=true" >}}sum(up){{< /highlight >}} is useful.'

    out = clean_markdown(raw, tmp_path)

    assert "```promql\nsum(up)\n```" in out
    assert "{{" not in out


def test_glossary_short_definition_is_lowercased_after_prepend(tmp_path):
    glossary_root = tmp_path / "glossary"
    glossary_root.mkdir()
    (glossary_root / "secret.md").write_text(
        "---\nshort_description: A Secret is a named object.\n---\n"
        "Full definition.\n",
        encoding="utf-8",
    )

    out = clean_markdown(
        '{{< glossary_definition term_id="secret" prepend="In Kubernetes, " >}}',
        tmp_path,
        glossary_root=glossary_root,
    )

    assert out == "In Kubernetes, a Secret is a named object."
    assert "{{" not in out


def test_glossary_short_definition_preserves_acronym_case(tmp_path):
    glossary_root = tmp_path / "glossary"
    glossary_root.mkdir()
    (glossary_root / "api.md").write_text(
        "---\nshort_description: API server component.\n---\n",
        encoding="utf-8",
    )

    out = clean_markdown(
        '{{< glossary_definition term_id="api" prepend="An " >}}',
        tmp_path,
        glossary_root=glossary_root,
    )

    assert out == "An API server component."
    assert "{{" not in out


def test_glossary_all_definition_cleans_body_with_same_parser(tmp_path):
    glossary_root = tmp_path / "glossary"
    glossary_root.mkdir()
    (glossary_root / "term.md").write_text(
        "---\nshort_description: Short form.\n---\n"
        'Full {{< glossary_tooltip text="definition" term_id="term" >}}.\n',
        encoding="utf-8",
    )

    out = clean_markdown(
        '{{< glossary_definition term_id="term" length="all" prepend="Meaning:" >}}',
        tmp_path,
        glossary_root=glossary_root,
    )

    assert out == "Meaning: full definition."
    assert "{{" not in out


def test_missing_glossary_file_returns_only_prepend(tmp_path):
    glossary_root = tmp_path / "glossary"
    glossary_root.mkdir()

    out = clean_markdown(
        '{{< glossary_definition term_id="missing" prepend="Prefix" >}}',
        tmp_path,
        glossary_root=glossary_root,
    )

    assert out == "Prefix"
    assert "{{" not in out


def test_mermaid_becomes_mermaid_code_block(tmp_path):
    raw = """{{< mermaid >}}
graph TD;
  A-->B;
{{< /mermaid >}}"""

    out = clean_markdown(raw, tmp_path)

    assert "```mermaid\ngraph TD;\n  A-->B;\n```" in out


def test_param_and_skew_use_document_version(tmp_path):
    raw = '{{< param "version" >}} {{< skew currentVersion >}} {{< skew currentVersionAddMinor -1 >}}'

    out = clean_markdown(raw, tmp_path, version="1.37")

    assert out == "1.37 1.37 1.36"


def test_tutorial_module_uses_title(tmp_path):
    raw = """{{< tutorials/module
      path="/docs/tutorials/kubernetes-basics/create-cluster/"
      alt="Module 1"
      title="1. Create a Kubernetes cluster" >}}"""

    out = clean_markdown(raw, tmp_path)

    assert out == "1. Create a Kubernetes cluster"


def test_index_landing_page_gets_index_content_type(tmp_path):
    docs_root = tmp_path / "docs"
    examples_root = tmp_path / "examples"
    index_path = docs_root / "concepts" / "_index.md"
    index_path.parent.mkdir(parents=True)
    examples_root.mkdir()
    index_path.write_text(
        "---\ntitle: Concepts\n---\n\n"
        "This page explains the main Kubernetes concepts for cluster users. "
        "It connects workloads, storage, networking, configuration, security, "
        "and cluster architecture so readers can understand how Kubernetes components work together.",
        encoding="utf-8",
    )

    doc = parse_file(index_path, docs_root, examples_root, "1.37")

    assert doc is not None
    assert doc.content_type == "index"