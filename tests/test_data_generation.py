"""
Tests for Data Generation Module

Unit tests for Task 2: Training & Test Data Generation
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from research.data_generation import (
    DatasetSplit,
    DatasetValidator,
    GenerationConfig,
    QAPair,
    SyntheticDataGenerator,
)
from research.data_generation.synthetic_data_generator import Difficulty, QuestionType


def make_pair(pair_id, question, **fields):
    """A pair with fixed text, so a test can work out the expected values."""
    values = {
        "answer": "answer",
        "context": f"context {pair_id}",
        "difficulty": Difficulty.EASY,
        "question_type": QuestionType.FACTUAL,
    }
    return QAPair(id=pair_id, question=question, **(values | fields))


class TestSyntheticDataGenerator:
    """Tests for SyntheticDataGenerator class."""

    def test_generator_initialization(self):
        """Test generator initializes correctly."""
        generator = SyntheticDataGenerator()
        assert generator.config.num_samples == 100
        assert len(generator.generated_pairs) == 0

    def test_generator_with_custom_config(self):
        """Test generator with custom configuration."""
        config = GenerationConfig(
            num_samples=50,
            difficulty_distribution={"easy": 0.5, "medium": 0.3, "hard": 0.2},
            seed=42,
        )
        generator = SyntheticDataGenerator(config)

        assert generator.config.num_samples == 50

    def test_generate_qa_pairs(self):
        """Answers and contexts are sentences of the document they came from."""
        generator = SyntheticDataGenerator(GenerationConfig(num_samples=10, seed=42))
        documents = [
            "Machine Learning is a subset of AI. It enables systems to learn from data.",
            "Python is a programming language. It is widely used in data science.",
        ]

        pairs = generator.generate_qa_pairs(documents, categories=["ml", "code"])

        assert Counter(p.source_document for p in pairs) == {"doc_0": 5, "doc_1": 5}
        assert len({p.id for p in pairs}) == 10
        for pair in pairs:
            index = int(pair.source_document.removeprefix("doc_"))
            assert pair.category == ["ml", "code"][index]
            assert pair.answer in documents[index]
            assert pair.context.removesuffix(".") in documents[index]
        assert generator.generated_pairs == pairs

    @pytest.mark.parametrize(
        ("wanted", "documents", "per_document"),
        [
            (10, 3, [4, 3, 3]),
            (2, 3, [1, 1, 0]),
            (0, 3, [0, 0, 0]),
        ],
    )
    def test_generate_qa_pairs_returns_the_number_asked_for(
        self, wanted, documents, per_document
    ):
        generator = SyntheticDataGenerator(GenerationConfig(seed=42))
        texts = [f"Document {i} has Content." for i in range(documents)]

        pairs = generator.generate_qa_pairs(texts, num_samples=wanted)

        counts = Counter(p.source_document for p in pairs)
        assert [counts[f"doc_{i}"] for i in range(documents)] == per_document

    @pytest.mark.parametrize("documents", [[], ["", "  \n"]])
    def test_generate_qa_pairs_without_text_returns_nothing(self, documents):
        generator = SyntheticDataGenerator(GenerationConfig(seed=42))

        assert generator.generate_qa_pairs(documents, num_samples=5) == []
        assert generator.generated_pairs == []

    def test_blank_documents_are_skipped_and_the_others_keep_their_number(self):
        generator = SyntheticDataGenerator(GenerationConfig(seed=42))

        pairs = generator.generate_qa_pairs(["", "Python is a language."], num_samples=3)

        assert [p.source_document for p in pairs] == ["doc_1"] * 3

    def test_topic_extraction(self):
        """Capitalised words over two letters, then quoted phrases, in order."""
        topics = SyntheticDataGenerator()._extract_topics(
            'Machine Learning enables AI systems, and Machine vision uses "deep nets".'
        )

        # The order must not depend on string hashing, or a seed fixes nothing.
        assert topics == ["Machine", "Learning", "deep nets"]

    def test_difficulty_selection(self):
        """A difficulty with no share is never chosen; a full share always is."""
        only_hard = {"easy": 0.0, "medium": 0.0, "hard": 1.0}
        generator = SyntheticDataGenerator(
            GenerationConfig(difficulty_distribution=only_hard, seed=42)
        )
        assert {generator._select_difficulty() for _ in range(50)} == {Difficulty.HARD}

        generator = SyntheticDataGenerator(
            GenerationConfig(
                difficulty_distribution={"easy": 0.5, "medium": 0.3, "hard": 0.2}, seed=42
            )
        )
        counts = Counter(generator._select_difficulty() for _ in range(5000))
        assert counts[Difficulty.EASY] / 5000 == pytest.approx(0.5, abs=0.03)
        assert counts[Difficulty.MEDIUM] / 5000 == pytest.approx(0.3, abs=0.03)
        assert counts[Difficulty.HARD] / 5000 == pytest.approx(0.2, abs=0.03)

    def test_generate_edge_cases(self):
        """Each edge case is a hard question derived from one base pair."""
        generator = SyntheticDataGenerator(GenerationConfig(seed=42))
        base_pairs = generator.generate_qa_pairs(
            ["Test document content."], num_samples=20
        )

        edge_cases = generator.generate_edge_cases(base_pairs, num_cases=5)

        assert len(edge_cases) == 5
        assert all(p.is_edge_case for p in edge_cases)
        assert {p.difficulty for p in edge_cases} == {Difficulty.HARD}
        origins = [p.metadata["derived_from"] for p in edge_cases]
        assert len(set(origins)) == 5
        assert set(origins) <= {p.id for p in base_pairs}

    def test_asking_for_no_extra_examples_returns_none(self):
        generator = SyntheticDataGenerator(GenerationConfig(seed=42))
        pairs = generator.generate_qa_pairs(
            ["Python is a language.", "Rust is a language."], num_samples=10
        )

        assert generator.generate_edge_cases(pairs, num_cases=0) == []
        assert generator.generate_negative_examples(pairs, num_negatives=0) == []
        assert generator.generate_edge_cases([]) == []
        assert generator.generate_negative_examples([]) == []

    def test_generate_negative_examples(self):
        """A negative keeps its question but gets the context of another one."""
        generator = SyntheticDataGenerator(GenerationConfig(seed=42))
        pairs = {
            p.id: p
            for p in generator.generate_qa_pairs(
                ["Python is a language.", "Rust is another language."], num_samples=10
            )
        }

        negatives = generator.generate_negative_examples(
            list(pairs.values()), num_negatives=10
        )

        assert len(negatives) == 10
        contexts = {p.context for p in pairs.values()}
        for negative in negatives:
            original = pairs[negative.metadata["original_pair"]]
            assert negative.is_negative
            assert negative.question == original.question
            assert negative.context in contexts - {original.context}

    @pytest.mark.parametrize("num_pairs", [1, 4])
    def test_no_negative_example_without_a_different_context(self, num_pairs):
        """The same context would still answer the question."""
        generator = SyntheticDataGenerator(GenerationConfig(seed=42))
        pairs = generator.generate_qa_pairs(
            ["Python is a language."], num_samples=num_pairs
        )

        assert generator.generate_negative_examples(pairs) == []

    def test_augment_with_paraphrasing(self):
        """Up to two different wordings per question, and never the original."""
        generator = SyntheticDataGenerator()
        pairs = [
            make_pair("p1", "What is Python?"),
            make_pair("p2", "Analyze the relationship between A and B."),
        ]

        augmented = generator.augment_with_paraphrasing(pairs, augmentation_factor=2)

        assert [p.question for p in augmented] == [
            "Can you explain Python?",
            "Could you describe Python?",
        ]
        assert {p.metadata["original_pair"] for p in augmented} == {"p1"}
        assert {p.answer for p in augmented} == {pairs[0].answer}

    def test_paraphrases_are_never_repeated(self):
        augmented = SyntheticDataGenerator().augment_with_paraphrasing(
            [make_pair("p1", "When did it start?")], augmentation_factor=5
        )

        questions = [p.question for p in augmented]
        assert len(questions) == len(set(questions)) > 0
        assert "When did it start?" not in questions

    def test_a_paraphrased_negative_stays_negative(self):
        """Losing the flag would label an unanswerable question answerable."""
        negative = make_pair("n1", "What is Python?", is_negative=True)
        edge_case = make_pair("e1", "What is Rust?", is_edge_case=True)

        augmented = SyntheticDataGenerator().augment_with_paraphrasing(
            [negative, edge_case], augmentation_factor=1
        )

        assert [(p.is_negative, p.is_edge_case) for p in augmented] == [
            (True, False),
            (False, True),
        ]

    def test_get_statistics(self):
        """Counts and average lengths, worked out by hand."""
        generator = SyntheticDataGenerator()
        generator.generated_pairs = [
            make_pair("1", "abcd", answer="ab", context="abc"),
            make_pair("2", "ab", answer="abcd", context="a", is_negative=True),
            make_pair(
                "3",
                "abc",
                answer="abc",
                context="ab",
                difficulty=Difficulty.HARD,
                question_type=QuestionType.ANALYTICAL,
                is_edge_case=True,
            ),
        ]

        assert generator.get_statistics().to_dict() == {
            "total_pairs": 3,
            "by_difficulty": {"easy": 2, "hard": 1},
            "by_type": {"factual": 2, "analytical": 1},
            "negative_count": 1,
            "edge_case_count": 1,
            "avg_question_length": 3.0,
            "avg_answer_length": 3.0,
            "avg_context_length": 2.0,
        }

    def test_export_dataset_json(self, tmp_path):
        """The file holds every pair and reads back as the same pairs."""
        generator = SyntheticDataGenerator(GenerationConfig(seed=42))
        pairs = generator.generate_qa_pairs(["Test content."], num_samples=5)

        output_path = tmp_path / "dataset.json"
        generator.export_dataset(str(output_path), format="json")

        data = json.loads(output_path.read_text(encoding="utf-8"))
        assert data["metadata"]["total_pairs"] == 5
        assert [QAPair.from_dict(d) for d in data["data"]] == pairs

    def test_export_of_chosen_pairs_describes_only_those(self, tmp_path):
        generator = SyntheticDataGenerator(GenerationConfig(seed=42))
        pairs = generator.generate_qa_pairs(["Test content."], num_samples=5)
        output_path = tmp_path / "dataset.json"

        for chosen in (pairs[:2], []):
            generator.export_dataset(str(output_path), pairs=chosen)
            data = json.loads(output_path.read_text(encoding="utf-8"))
            assert [d["id"] for d in data["data"]] == [p.id for p in chosen]
            assert data["metadata"]["total_pairs"] == len(chosen)
            assert data["metadata"]["statistics"]["total_pairs"] == len(chosen)

    def test_export_dataset_jsonl(self, tmp_path):
        """One pair per line."""
        generator = SyntheticDataGenerator(GenerationConfig(seed=42))
        pairs = generator.generate_qa_pairs(["Test content."], num_samples=3)

        output_path = tmp_path / "dataset.jsonl"
        generator.export_dataset(str(output_path), format="jsonl")

        lines = output_path.read_text(encoding="utf-8").splitlines()
        assert [QAPair.from_dict(json.loads(line)) for line in lines] == pairs

    def test_clear(self):
        """Test clearing generated pairs."""
        generator = SyntheticDataGenerator()
        generator.generate_qa_pairs(["Content."], num_samples=5)

        assert len(generator.generated_pairs) > 0

        generator.clear()

        assert len(generator.generated_pairs) == 0


class TestDatasetValidator:
    """Tests for DatasetValidator class."""

    def test_validator_initialization(self):
        """Test validator initializes correctly."""
        validator = DatasetValidator(seed=42)
        assert validator.seed == 42

    def test_create_splits_simple(self):
        """Every pair lands in exactly one split."""
        pairs = [make_pair(str(i), f"Question {i}?") for i in range(100)]

        split = DatasetValidator(seed=42).create_splits(
            pairs, ratios=(0.7, 0.15, 0.15), stratify_by=None
        )

        sizes = (len(split.train), len(split.validation), len(split.test))
        assert sizes == (70, 15, 15)
        ids = [p.id for p in split.train + split.validation + split.test]
        assert sorted(ids) == sorted(p.id for p in pairs)

    def test_create_splits_stratified(self):
        """Each split keeps the 60/40 mix of easy and hard pairs."""
        pairs = [make_pair(f"e{i}", "q") for i in range(60)] + [
            make_pair(f"h{i}", "q", difficulty=Difficulty.HARD) for i in range(40)
        ]

        split = DatasetValidator(seed=42).create_splits(
            pairs, ratios=(0.8, 0.1, 0.1), stratify_by="difficulty"
        )

        assert split.stratify_by == "difficulty"
        for part, easy, hard in (
            (split.train, 48, 32),
            (split.validation, 6, 4),
            (split.test, 6, 4),
        ):
            assert Counter(p.difficulty.value for p in part) == {
                "easy": easy,
                "hard": hard,
            }

    def test_check_leakage_no_leakage(self):
        """Different questions and contexts in every split."""
        leakage = DatasetValidator().check_leakage(
            DatasetSplit(
                train=[make_pair("a", "one", context="c1")],
                validation=[make_pair("b", "two", context="c2")],
                test=[make_pair("c", "three", context="c3")],
            )
        )

        assert not leakage.has_leakage
        assert leakage.leakage_score == 0.0
        assert leakage.duplicate_questions == []
        assert leakage.duplicate_contexts == []

    def test_check_leakage_compares_every_pair_of_splits(self):
        """Case and outer spaces do not hide a copy."""
        report = DatasetValidator().check_leakage(
            DatasetSplit(
                train=[make_pair("t1", "alpha", context="c1")],
                validation=[
                    make_pair("v1", " Alpha", context="c2"),
                    make_pair("v2", "beta", context="c3"),
                ],
                test=[
                    make_pair("s1", "beta", context="c4"),
                    make_pair("s2", "gamma", context="C1"),
                ],
            )
        )

        assert report.duplicate_questions == [
            {"validation_id": "v1", "train_id": "t1", "question": " Alpha"},
            {"test_id": "s1", "validation_id": "v2", "question": "beta"},
        ]
        assert report.duplicate_contexts == [{"test_id": "s2", "train_id": "t1"}]
        assert report.has_leakage
        assert report.leakage_score == 3 / 4

    def test_check_leakage_between_validation_and_test_only(self):
        """A test set that repeats the tuning set does not measure anything new."""
        report = DatasetValidator().check_leakage(
            DatasetSplit(
                train=[make_pair("t1", "alpha", context="c1")],
                validation=[make_pair("v1", "beta", context="c2")],
                test=[make_pair("s1", "beta", context="c2")],
            )
        )

        assert report.has_leakage
        assert report.leakage_score == 1.0

    def test_calculate_quality_metrics(self):
        """Every score, worked out by hand on four pairs."""
        pairs = [
            make_pair("1", "one two", answer="three", category="a"),
            make_pair("2", "one two", answer="four", category="a"),
            make_pair("3", "five six", answer="seven", category="a"),
            make_pair("4", "eight nine", answer="", category="b"),
        ]

        metrics = DatasetValidator().calculate_quality_metrics(pairs)

        assert metrics.completeness == 3 / 4
        assert metrics.unique_question_ratio == 3 / 4
        # 9 different words of 11, doubled and capped at 1.
        assert metrics.diversity_score == 1.0
        # Three pairs against one: mean 2, deviation 1, so 1 - 1/2.
        assert metrics.balance_score == pytest.approx(0.5)
        assert metrics.avg_question_length == (7 + 7 + 8 + 10) / 4
        assert metrics.avg_answer_length == (5 + 4 + 5 + 0) / 4
        assert metrics.overall_score == pytest.approx(
            0.75 * 0.3 + 1.0 * 0.25 + 0.5 * 0.25 + 0.75 * 0.2
        )

    def test_validate_accepts_a_clean_dataset(self):
        split = DatasetSplit(
            train=[make_pair("t", "alpha one", answer="red", context="c1")],
            validation=[make_pair("v", "beta two", answer="green", context="c2")],
            test=[make_pair("s", "gamma three", answer="blue", context="c3")],
        )

        report = DatasetValidator().validate(split, dataset_name="Test Dataset")

        assert report.dataset_name == "Test Dataset"
        assert report.is_valid
        assert report.issues == []
        assert report.warnings == []
        assert report.quality_grade == "A"
        assert report.difficulty_distribution["train"] == {"easy": 1}

    def test_validate_rejects_leakage_and_an_empty_split(self):
        split = DatasetSplit(
            train=[make_pair("t", "alpha", context="c1")],
            validation=[],
            test=[make_pair("s", "alpha", context="c1")],
        )

        report = DatasetValidator().validate(split)

        assert not report.is_valid
        assert report.quality_grade == "F"
        assert report.issues == [
            "Validation set is empty",
            "Severe data leakage detected: 100.0%",
            "validation has low completeness: 0.0%",
        ]

    def test_export_report(self, tmp_path):
        """The file holds the report's own values."""
        validator = DatasetValidator(seed=42)
        pairs = [make_pair(str(i), f"Question {i}?") for i in range(20)]
        report = validator.validate(validator.create_splits(pairs), "Exported")

        output_path = tmp_path / "report.json"
        validator.export_report(report, str(output_path))

        data = json.loads(output_path.read_text(encoding="utf-8"))
        assert data["dataset_name"] == "Exported"
        assert data["quality_grade"] == report.quality_grade
        assert data["split_info"]["total_size"] == 20

    def test_export_splits(self, tmp_path):
        """One file per split, with that split's pairs."""
        validator = DatasetValidator(seed=42)
        pairs = [make_pair(str(i), f"Question {i}?") for i in range(10)]
        split = validator.create_splits(pairs, ratios=(0.6, 0.2, 0.2))

        paths = validator.export_splits(split, str(tmp_path / "splits"))

        assert set(paths) == {"train", "validation", "test"}
        for name, path in paths.items():
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            assert [d["id"] for d in data] == [p.id for p in split.get_split(name)]
        assert (len(split.train), len(split.validation), len(split.test)) == (6, 2, 2)

    def test_generate_statistics_report(self):
        """Counts, ratios and lengths over all three splits."""
        split = DatasetSplit(
            train=[
                make_pair("1", "ab", answer="a", context="abc", category="x"),
                make_pair("2", "abcd", answer="abc", context="abc", is_negative=True),
            ],
            validation=[make_pair("3", "ab", answer="ab", context="abc")],
            test=[make_pair("4", "ab", answer="ab", context="abc", is_edge_case=True)],
        )

        stats = DatasetValidator().generate_statistics_report(split)

        assert stats["summary"]["total_pairs"] == 4
        assert stats["summary"]["actual_ratios"] == [0.5, 0.25, 0.25]
        assert stats["difficulty_counts"] == {"easy": 4}
        assert stats["category_counts"] == {"x": 1, "": 3}
        assert stats["length_stats"] == {
            "avg_question_length": 2.5,
            "avg_answer_length": 2.0,
            "avg_context_length": 3.0,
        }
        assert stats["special_counts"] == {"negative_examples": 1, "edge_cases": 1}


class TestQAPair:
    """Tests for QAPair dataclass."""

    def test_qa_pair_creation(self):
        """Test creating QA pair."""
        pair = QAPair(
            id="qa_001",
            question="What is AI?",
            answer="Artificial Intelligence",
            context="AI is the simulation...",
            difficulty=Difficulty.EASY,
            question_type=QuestionType.FACTUAL,
        )

        assert pair.id == "qa_001"
        assert pair.difficulty == Difficulty.EASY
        assert not pair.is_negative
        assert not pair.is_edge_case

    def test_to_dict(self):
        """Test converting to dictionary."""
        pair = QAPair(
            id="qa_001",
            question="What is AI?",
            answer="Artificial Intelligence",
            context="AI is the simulation...",
            difficulty=Difficulty.MEDIUM,
            question_type=QuestionType.INFERENTIAL,
        )

        d = pair.to_dict()

        assert d["difficulty"] == "medium"
        assert d["question_type"] == "inferential"

    def test_from_dict(self):
        """Test creating from dictionary."""
        d = {
            "id": "qa_001",
            "question": "What is AI?",
            "answer": "Artificial Intelligence",
            "context": "AI is the simulation...",
            "difficulty": "hard",
            "question_type": "multi_hop",
            "category": "test",
            "source_document": "doc_1",
            "is_negative": False,
            "is_edge_case": True,
            "metadata": {},
            "generated_at": "2024-01-01T00:00:00",
        }

        pair = QAPair.from_dict(d)

        assert pair.difficulty == Difficulty.HARD
        assert pair.question_type == QuestionType.MULTI_HOP
        assert pair.is_edge_case


class TestDatasetSplit:
    """Tests for DatasetSplit dataclass."""

    def test_split_total_size(self):
        """Test total size calculation."""
        split = DatasetSplit(
            train=[QAPair("1", "q", "a", "c", Difficulty.EASY, QuestionType.FACTUAL)]
            * 70,
            validation=[QAPair("2", "q", "a", "c", Difficulty.EASY, QuestionType.FACTUAL)]
            * 15,
            test=[QAPair("3", "q", "a", "c", Difficulty.EASY, QuestionType.FACTUAL)] * 15,
        )

        assert split.total_size == 100

    def test_get_split_by_name(self):
        """Test getting split by name."""
        split = DatasetSplit(
            train=[QAPair("1", "q", "a", "c", Difficulty.EASY, QuestionType.FACTUAL)],
            validation=[
                QAPair("2", "q", "a", "c", Difficulty.EASY, QuestionType.FACTUAL)
            ],
            test=[],
        )

        assert len(split.get_split("train")) == 1
        assert len(split.get_split("validation")) == 1
        assert len(split.get_split("test")) == 0
