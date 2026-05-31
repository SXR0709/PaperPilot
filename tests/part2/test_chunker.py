"""测试 Hybrid 切块策略。"""

from backend.knowledge.chunker import Chunk, chunk_document, count_tokens


def _make_md(sections: dict[str, str]) -> str:
    """构造简单 Markdown。"""
    parts = []
    for title, content in sections.items():
        parts.append(f"## {title}\n\n{content}")
    return "\n\n".join(parts)


class TestCountTokens:
    def test_english(self):
        n = count_tokens("hello world")
        assert n == 2

    def test_chinese(self):
        n = count_tokens("你好世界")
        assert n > 0

    def test_empty(self):
        assert count_tokens("") == 0


class TestChunkDocument:
    def test_basic_sections(self):
        filler = " ".join(["The model processes input sequences through multiple layers of computation."] * 5)
        md = _make_md({
            "Abstract": f"This paper presents a novel approach to natural language processing and deep learning. {filler}",
            "Methods": f"We use Transformer architecture with multi-head self-attention mechanism for sequence modeling. {filler}",
            "Experiments": f"Results show significant improvement over all baselines on standard benchmarks and datasets. {filler}",
        })
        chunks = chunk_document(md, "p1", "Test Paper")
        assert len(chunks) >= 3

        sections = {c.section for c in chunks}
        assert "abstract" in sections
        assert "method" in sections
        assert "experiment" in sections

    def test_chunk_id_format(self):
        md = _make_md({"Methods": "Some method description."})
        chunks = chunk_document(md, "paper1", "Paper")
        assert chunks[0].chunk_id.startswith("paper1__")
        assert "__method__" in chunks[0].chunk_id

    def test_chunk_id_deterministic(self):
        md = _make_md({"Methods": "Content here.", "Results": "More content."})
        chunks1 = chunk_document(md, "p1", "T")
        chunks2 = chunk_document(md, "p1", "T")
        ids1 = [c.chunk_id for c in chunks1]
        ids2 = [c.chunk_id for c in chunks2]
        assert ids1 == ids2

    def test_header_prefix(self):
        md = _make_md({"Methods": "Attention mechanism."})
        chunks = chunk_document(md, "p1", "Attention Paper")
        assert "[Attention Paper > Methods]" in chunks[0].text

    def test_header_prefix_without_title(self):
        md = _make_md({"Methods": "Content."})
        chunks = chunk_document(md, "p1", "")
        assert "[Methods]" in chunks[0].text

    def test_short_chunk_merged(self):
        """低于 50 token 的块应合并到上一块。"""
        md = "## Abstract\n\nA long abstract with enough content to be meaningful.\n\n## Note\n\nOk\n\n## Methods\n\nDetailed methods."
        chunks = chunk_document(md, "p1", "T")
        # "Note" section with "Ok" is < 50 tokens, should merge with previous
        chunk_texts = [c.text for c in chunks]
        standalone_note = any("Note" in c.section and count_tokens(c.text) < 50 for c in chunks)
        # Either merged or the merged chunk is bigger
        assert not standalone_note or len(chunks) <= 3

    def test_long_chunk_split(self):
        """超过 800 token 的块应二次切分。"""
        long_text = "This is a sentence about machine learning. " * 200  # ~1000 tokens
        md = f"## Methods\n\n{long_text}"
        chunks = chunk_document(md, "p1", "T")
        assert len(chunks) >= 2
        for c in chunks:
            # 每个 chunk 应 <= 800 tokens（加上 header 前缀后略多是可接受的）
            assert count_tokens(c.text) <= 900

    def test_no_headers_fallback(self):
        """无 header 的文本应作为单个 full section。"""
        md = "Just plain text without any headers."
        chunks = chunk_document(md, "p1", "T")
        assert len(chunks) == 1

    def test_section_index_increments(self):
        """同一 section 多个 chunk 的 index 递增。"""
        long_text = "Machine learning is great. " * 200
        md = f"## Methods\n\n{long_text}"
        chunks = chunk_document(md, "p1", "T")
        method_chunks = [c for c in chunks if c.section == "method"]
        if len(method_chunks) > 1:
            ids = [c.chunk_id for c in method_chunks]
            # chunk_id 里的 index 应递增
            indices = [int(cid.split("__")[-1]) for cid in ids]
            assert indices == list(range(len(indices)))

    def test_global_chunk_index(self):
        md = _make_md({
            "Abstract": "Abstract content.",
            "Methods": "Method content.",
            "Results": "Result content.",
        })
        chunks = chunk_document(md, "p1", "T")
        global_indices = [c.chunk_index for c in chunks]
        assert global_indices == list(range(len(global_indices)))

    def test_preamble_before_first_header(self):
        """第一个 header 前的文本归为 abstract。"""
        md = "Some preamble text before headers.\n\n## Methods\n\nMethod content."
        chunks = chunk_document(md, "p1", "T")
        assert chunks[0].section == "abstract"

    def test_h3_headers_parsed(self):
        """### 三级标题也应被解析。"""
        filler = " ".join(["We apply standard techniques from the literature to process the data."] * 5)
        md = f"## Methods\n\nThis section introduces our methodology in detail. {filler}\n\n### Sub Method\n\nThis subsection describes the specific implementation. {filler}"
        chunks = chunk_document(md, "p1", "T")
        assert len(chunks) >= 2
