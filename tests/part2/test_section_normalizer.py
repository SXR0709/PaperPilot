"""测试章节标准化映射。"""

from backend.knowledge.section_normalizer import normalize_section


class TestNormalize:
    def test_methods_variants(self):
        assert normalize_section("Methods") == "method"
        assert normalize_section("Methodology") == "method"
        assert normalize_section("Proposed Approach") == "method"
        assert normalize_section("Proposed Method") == "method"

    def test_experiment_variants(self):
        assert normalize_section("Experiments") == "experiment"
        assert normalize_section("Evaluation") == "experiment"
        assert normalize_section("Results") == "experiment"
        assert normalize_section("Experimental Results") == "experiment"

    def test_conclusion_variants(self):
        assert normalize_section("Conclusions") == "conclusion"
        assert normalize_section("Discussion") == "conclusion"
        assert normalize_section("Summary") == "conclusion"

    def test_introduction_variants(self):
        assert normalize_section("Introduction") == "introduction"
        assert normalize_section("Related Work") == "introduction"
        assert normalize_section("Background") == "introduction"
        assert normalize_section("Preliminaries") == "introduction"

    def test_abstract(self):
        assert normalize_section("Abstract") == "abstract"

    def test_case_insensitive(self):
        assert normalize_section("METHODS") == "method"
        assert normalize_section("methods") == "method"
        assert normalize_section("Methods") == "method"

    def test_strip_numbering(self):
        assert normalize_section("3. Methods") == "method"
        assert normalize_section("4.1 Experimental Results") == "experiment"
        assert normalize_section("1 Introduction") == "introduction"

    def test_unknown_preserved(self):
        assert normalize_section("Limitations") == "Limitations"
        assert normalize_section("Appendix A") == "Appendix A"
        assert normalize_section("Acknowledgments") == "Acknowledgments"

    def test_identity_mapping(self):
        assert normalize_section("method") == "method"
        assert normalize_section("experiment") == "experiment"
        assert normalize_section("conclusion") == "conclusion"
