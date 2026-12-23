"""
Tests for Data Catalog Module

Unit tests for Task 1: Data Source Discovery
"""

import json
import os
import time
from pathlib import Path

import pytest

from research.data_catalog import (
    DataProfiler,
    DataSource,
    DataSourceCatalog,
    SourceType,
)
from research.data_catalog.data_source_catalog import DataFormat


class TestDataSourceCatalog:
    """Tests for DataSourceCatalog class."""

    def test_catalog_initialization(self):
        """Test catalog initializes correctly."""
        catalog = DataSourceCatalog("test_catalog")
        assert catalog.catalog_name == "test_catalog"
        assert len(catalog.sources) == 0

    def test_discover_sources_from_directory(self, tmp_path):
        """Known formats are catalogued with their type and size."""
        (tmp_path / "test.json").write_text('{"key": "value"}')
        (tmp_path / "data.csv").write_text("col1,col2\n1,2\n3,4")
        (tmp_path / "document.txt").write_text("Sample text content")
        (tmp_path / "program.exe").write_text("not a data source")

        sources = DataSourceCatalog().discover_sources([str(tmp_path)])

        assert {(s.name, s.format, s.source_type, s.size_bytes) for s in sources} == {
            ("test.json", DataFormat.JSON, SourceType.SEMI_STRUCTURED, 16),
            ("data.csv", DataFormat.CSV, SourceType.STRUCTURED, 17),
            ("document.txt", DataFormat.TXT, SourceType.UNSTRUCTURED, 19),
        }

    def test_discovery_skips_hidden_folders(self, tmp_path):
        """`.git` and `.venv` hold files with known extensions, but no sources."""
        for name in (
            "readme.md",
            "docs/guide.md",
            ".git/description.txt",
            ".git/refs/notes.txt",
            "docs/.cache/page.html",
            ".secret.json",
        ):
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x")

        def found(**options):
            sources = DataSourceCatalog().discover_sources([str(tmp_path)], **options)
            return [Path(s.location).relative_to(tmp_path).as_posix() for s in sources]

        assert found() == ["readme.md", "docs/guide.md"]
        assert found(recursive=False) == ["readme.md"]
        assert len(found(include_hidden=True)) == 6

    def test_discovery_does_not_enter_hidden_folders(self, tmp_path, monkeypatch):
        """Filtering afterwards would still read every object of a large `.git`."""
        (tmp_path / ".git" / "objects").mkdir(parents=True)
        (tmp_path / "docs").mkdir()
        entered = []
        scandir = os.scandir

        def spy(path):
            entered.append(Path(path).relative_to(tmp_path).as_posix())
            return scandir(path)

        monkeypatch.setattr(os, "scandir", spy)
        DataSourceCatalog().discover_sources([str(tmp_path)])

        assert entered == [".", "docs"]

    def test_a_hidden_folder_named_as_the_start_is_searched(self, tmp_path):
        folder = tmp_path / ".notes"
        folder.mkdir()
        (folder / "a.txt").write_text("x")

        sources = DataSourceCatalog().discover_sources([str(folder)])

        assert [s.name for s in sources] == ["a.txt"]

    def test_discover_sources_with_recursive(self, tmp_path):
        """Test recursive discovery."""
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        (subdir / "nested.json").write_text("{}")
        (tmp_path / "root.json").write_text("{}")

        catalog = DataSourceCatalog()

        # Non-recursive
        sources_flat = catalog.discover_sources([str(tmp_path)], recursive=False)
        assert len(sources_flat) == 1

        catalog = DataSourceCatalog()

        # Recursive
        sources_recursive = catalog.discover_sources([str(tmp_path)], recursive=True)
        assert len(sources_recursive) == 2

    def test_format_detection(self):
        """Test format detection by extension."""
        catalog = DataSourceCatalog()

        assert catalog._detect_format("test.pdf") == DataFormat.PDF
        assert catalog._detect_format("data.json") == DataFormat.JSON
        assert catalog._detect_format("table.csv") == DataFormat.CSV
        assert catalog._detect_format("doc.docx") == DataFormat.DOCX
        assert catalog._detect_format("unknown.xyz") == DataFormat.UNKNOWN

    def test_type_detection(self):
        """Test source type detection."""
        catalog = DataSourceCatalog()

        assert catalog._detect_type(DataFormat.CSV) == SourceType.STRUCTURED
        assert catalog._detect_type(DataFormat.JSON) == SourceType.SEMI_STRUCTURED
        assert catalog._detect_type(DataFormat.PDF) == SourceType.UNSTRUCTURED

    def test_add_source_manually(self):
        """Test adding a source manually."""
        catalog = DataSourceCatalog()

        source = DataSource(
            source_id="test_001",
            name="Test Source",
            source_type=SourceType.STRUCTURED,
            format=DataFormat.CSV,
            location="/path/to/file.csv",
            size_bytes=1024,
        )

        catalog.add_source(source)
        assert "test_001" in catalog.sources
        assert catalog.get_source("test_001") == source

    def test_remove_source(self):
        """Test removing a source."""
        catalog = DataSourceCatalog()

        source = DataSource(
            source_id="test_001",
            name="Test Source",
            source_type=SourceType.STRUCTURED,
            format=DataFormat.CSV,
            location="/path/to/file.csv",
            size_bytes=1024,
        )

        catalog.add_source(source)
        assert catalog.remove_source("test_001")
        assert "test_001" not in catalog.sources
        assert not catalog.remove_source("nonexistent")

    def test_search_sources(self, tmp_path):
        """Test searching sources with filters."""
        # Create test files
        (tmp_path / "data.csv").write_text("a,b\n1,2")
        (tmp_path / "report.pdf").touch()
        (tmp_path / "config.json").write_text("{}")

        catalog = DataSourceCatalog()
        catalog.discover_sources([str(tmp_path)])

        # Search by type
        structured = catalog.search_sources(source_type=SourceType.STRUCTURED)
        assert len(structured) == 1

        # Search by format
        json_sources = catalog.search_sources(format=DataFormat.JSON)
        assert len(json_sources) == 1

        # Search by query
        data_sources = catalog.search_sources(query="data")
        assert len(data_sources) == 1

    def test_get_statistics(self, tmp_path):
        """Counts per type and format, and the total size."""
        (tmp_path / "data.csv").write_text("a,b\n1,2")
        (tmp_path / "more.csv").write_text("a")
        (tmp_path / "doc.pdf").touch()
        catalog = DataSourceCatalog()
        sources = catalog.discover_sources([str(tmp_path)])
        sources[0].quality_metrics["overall"] = 0.5
        sources[1].quality_metrics["overall"] = 1.0

        stats = catalog.get_statistics()

        assert stats.total_sources == 3
        assert stats.by_type == {"structured": 2, "unstructured": 1}
        assert stats.by_format == {"csv": 2, "pdf": 1}
        assert stats.total_size_bytes == 7 + 1
        assert stats.avg_quality_score == 0.75

    def test_generate_catalog_report(self, tmp_path):
        """The report lists the sources and sums them up."""
        (tmp_path / "test.json").write_text('{"data": 1}')
        catalog = DataSourceCatalog("test")
        (source,) = catalog.discover_sources([str(tmp_path)])

        report = catalog.generate_catalog_report()

        assert report["catalog_name"] == "test"
        assert report["sources"] == [source.to_dict()]
        assert report["statistics"]["total_sources"] == 1
        assert report["summary"] == {
            "total_documents": 1,
            "total_size_mb": 0.0,
            "types_distribution": {"semi_structured": 1},
            "formats_distribution": {"json": 1},
        }

    def test_export_catalog_json(self, tmp_path):
        """The file holds the catalogued sources."""
        (tmp_path / "data.csv").write_text("a,b")
        catalog = DataSourceCatalog()
        (source,) = catalog.discover_sources([str(tmp_path)])

        output_path = tmp_path / "catalog.json"
        catalog.export_catalog(str(output_path), format="json")

        data = json.loads(output_path.read_text(encoding="utf-8"))
        assert [DataSource.from_dict(s) for s in data["sources"]] == [source]

    def test_add_relationship(self):
        """Test adding relationships between sources."""
        catalog = DataSourceCatalog()

        catalog.add_relationship(
            source_id="src_1",
            target_id="src_2",
            relationship_type="derived_from",
            metadata={"confidence": 0.9},
        )

        assert len(catalog.relationships) == 1
        assert catalog.relationships[0]["type"] == "derived_from"


class TestDataProfiler:
    """Tests for DataProfiler class."""

    def test_profiler_initialization(self):
        """Test profiler initializes correctly."""
        profiler = DataProfiler()
        assert profiler.profiles_cache == {}

    def test_profile_csv_file(self, tmp_path):
        """One blank name in three rows of three columns."""
        csv_file = tmp_path / "test.csv"
        csv_file.write_text(
            "name,age,email\n"
            "John,30,john@test.com\n"
            "Jane,25,jane@test.com\n"
            ",28,bob@test.com"
        )

        report = DataProfiler().profile_file(str(csv_file))

        assert (report.row_count, report.column_count) == (3, 3)
        assert report.completeness == pytest.approx(8 / 9)
        name, age, email = report.column_profiles
        assert (name.data_type, name.null_count, name.unique_count) == ("string", 1, 2)
        assert (age.data_type, age.min_value, age.max_value) == ("numeric", 25.0, 30.0)
        assert age.mean_value == pytest.approx(83 / 3)
        assert email.data_type == "email"

    def test_profile_json_file(self, tmp_path):
        """A list of objects is a table; a missing key is a missing value."""
        json_file = tmp_path / "test.json"
        json_file.write_text('[{"name": "John", "age": 30}, {"name": "Jane"}]')

        report = DataProfiler().profile_file(str(json_file))

        assert (report.row_count, report.column_count) == (2, 2)
        assert [p.name for p in report.column_profiles] == ["name", "age"]
        assert report.completeness == 3 / 4
        assert report.validity == 1.0

    def test_profile_json_with_a_single_object(self, tmp_path):
        """A settings file is one row, not an empty data set."""
        json_file = tmp_path / "package.json"
        json_file.write_text(
            '{"name": "app", "private": true, "main": null, "scripts": {"dev": "x"}}'
        )

        report = DataProfiler().profile_file(str(json_file))

        assert (report.row_count, report.column_count) == (1, 4)
        assert report.statistics["structure"] == "single_object"
        assert [p.name for p in report.column_profiles] == [
            "name",
            "private",
            "main",
            "scripts",
        ]
        assert report.completeness == 3 / 4
        assert report.issues == []

    def test_profile_json_with_a_list_of_plain_values(self, tmp_path):
        json_file = tmp_path / "numbers.json"
        json_file.write_text("[4, 8, null, 6]")

        report = DataProfiler().profile_file(str(json_file))

        assert (report.row_count, report.column_count) == (4, 1)
        assert report.completeness == 3 / 4
        assert report.column_profiles[0].mean_value == 6.0

    @pytest.mark.parametrize(
        ("content", "validity", "issues"), [("{}", 1.0, 0), ("[]", 1.0, 0), ("{", 0.0, 1)]
    )
    def test_profile_json_without_data(self, tmp_path, content, validity, issues):
        json_file = tmp_path / "empty.json"
        json_file.write_text(content)

        report = DataProfiler().profile_file(str(json_file))

        assert report.completeness == 0.0
        assert report.validity == validity
        assert len(report.issues) == issues

    def test_profile_text_file(self, tmp_path):
        """Lines, words and characters are counted."""
        text_file = tmp_path / "test.txt"
        text_file.write_text("One two three.\nFour five.\nSix.")

        report = DataProfiler().profile_file(str(text_file))

        assert report.row_count == 3
        assert report.statistics["word_count"] == 6
        assert report.statistics["character_count"] == 30
        assert report.statistics["avg_line_length"] == 10.0
        assert report.completeness == 1.0

    def test_column_type_inference(self):
        """Test column type inference."""
        profiler = DataProfiler()

        assert profiler._infer_type(["1", "2", "3.5"]) == "numeric"
        assert profiler._infer_type(["true", "false", "true"]) == "boolean"
        assert profiler._infer_type(["2024-01-01", "2024-02-01"]) == "date"
        assert profiler._infer_type(["hello", "world"]) == "string"

    def test_quality_grade(self):
        """Test quality score to grade conversion."""
        profiler = DataProfiler()

        assert profiler._grade_quality(0.95) == "A"
        assert profiler._grade_quality(0.85) == "B"
        assert profiler._grade_quality(0.75) == "C"
        assert profiler._grade_quality(0.65) == "D"
        assert profiler._grade_quality(0.55) == "F"

    @pytest.mark.parametrize(
        ("age_days", "expected"),
        [
            (0, "current (< 1 day)"),
            (3, "recent (< 1 week)"),
            (20, "moderate (< 1 month)"),
            (100, "dated (< 1 year)"),
            (400, "stale (> 1 year)"),
        ],
    )
    def test_timeliness_assessment(self, tmp_path, age_days, expected):
        """The label follows the age of the file."""
        test_file = tmp_path / "file.txt"
        test_file.write_text("content")
        modified = time.time() - age_days * 86400
        os.utime(test_file, (modified, modified))

        assert DataProfiler()._assess_timeliness(test_file) == expected

    def test_overall_quality_score(self, tmp_path):
        """Complete data: 1.0, 0.9, 0.7 and 1.0 at weights .3, .25, .25 and .2."""
        csv_file = tmp_path / "complete.csv"
        csv_file.write_text("a,b,c\n1,2,3\n4,5,6")

        report = DataProfiler().profile_file(str(csv_file))

        assert report.overall_score == pytest.approx(0.3 + 0.225 + 0.175 + 0.2)

    def test_compare_profiles(self, tmp_path):
        """Differences are first minus second."""
        (tmp_path / "file1.csv").write_text("a,b\n1,")
        (tmp_path / "file2.csv").write_text("a\n1\n2\n3")
        profiler = DataProfiler()
        report1 = profiler.profile_file(str(tmp_path / "file1.csv"))
        report2 = profiler.profile_file(str(tmp_path / "file2.csv"))

        comparison = profiler.compare_profiles(report1, report2)

        assert comparison["source1"] == "file1.csv"
        assert comparison["source2"] == "file2.csv"
        assert comparison["size_comparison"] == {"rows_diff": -2, "columns_diff": 1}
        assert comparison["quality_comparison"]["completeness_diff"] == -0.5

    def test_generate_summary_report(self, tmp_path):
        """Totals, the mean score and how many files fall in each band."""
        (tmp_path / "file1.txt").write_text("one\ntwo")
        (tmp_path / "file2.json").write_text("not json")
        profiler = DataProfiler()
        good = profiler.profile_file(str(tmp_path / "file1.txt"))
        broken = profiler.profile_file(str(tmp_path / "file2.json"))

        summary = profiler.generate_summary_report([good, broken])

        assert summary["total_sources"] == 2
        assert summary["total_rows"] == 2
        assert summary["total_size_bytes"] == 7 + 8
        assert summary["average_quality"] == pytest.approx((0.875 + 0.0) / 2)
        assert summary["quality_distribution"] == {
            "excellent": 0,
            "good": 1,
            "fair": 0,
            "poor": 1,
        }
        assert summary["common_issues"] == broken.issues


class TestDataSource:
    """Tests for DataSource dataclass."""

    def test_dataclass_creation(self):
        """Test creating DataSource."""
        source = DataSource(
            source_id="test_001",
            name="Test",
            source_type=SourceType.STRUCTURED,
            format=DataFormat.CSV,
            location="/path/to/file",
            size_bytes=1024,
        )

        assert source.source_id == "test_001"
        assert source.source_type == SourceType.STRUCTURED

    def test_to_dict(self):
        """Test converting to dictionary."""
        source = DataSource(
            source_id="test_001",
            name="Test",
            source_type=SourceType.STRUCTURED,
            format=DataFormat.CSV,
            location="/path/to/file",
            size_bytes=1024,
        )

        d = source.to_dict()

        assert d["source_type"] == "structured"
        assert d["format"] == "csv"

    def test_from_dict(self):
        """Test creating from dictionary."""
        d = {
            "source_id": "test_001",
            "name": "Test",
            "source_type": "structured",
            "format": "csv",
            "location": "/path/to/file",
            "size_bytes": 1024,
        }

        source = DataSource.from_dict(d)

        assert source.source_type == SourceType.STRUCTURED
        assert source.format == DataFormat.CSV
