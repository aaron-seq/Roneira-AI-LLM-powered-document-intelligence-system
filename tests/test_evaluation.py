"""
Tests for Evaluation Module

Unit tests for Task 6: Accuracy Evaluation
"""

import json
import math
import re
from html.parser import HTMLParser

import pytest

from research.evaluation import (
    ChartType,
    EvaluationMetrics,
    EvaluationResult,
    MetricsDashboard,
    RAGEvaluator,
)
from research.evaluation.rag_evaluator import EvaluationSample


class TestRAGEvaluator:
    """Tests for RAGEvaluator class."""

    def test_evaluator_initialization(self):
        """Test evaluator initializes correctly."""
        evaluator = RAGEvaluator()

        assert evaluator.cost_per_1k_tokens == 0.002
        assert evaluator.llm_judge is None

    def test_evaluate_averages_a_perfect_and_a_failed_sample(self):
        perfect = {
            "query": "What is AI?",
            "expected_answer": "AI is software.",
            "actual_answer": "AI is software.",
            "retrieved_contexts": ["AI is software."],
            "ground_truth_contexts": ["AI is software."],
            "latency": 1.0,
        }
        failed = {
            "query": "Who wrote Hamlet?",
            "expected_answer": "Shakespeare did.",
            "actual_answer": "Bananas are yellow.",
            "retrieved_contexts": ["Trains run daily."],
            "ground_truth_contexts": ["Shakespeare wrote Hamlet."],
            "latency": 3.0,
        }

        result = RAGEvaluator().evaluate([perfect, failed], dataset_name="Test")

        assert result.dataset_name == "Test"
        assert result.num_samples == 2
        for name in ("mrr", "ndcg", "context_precision", "bleu", "rouge_l"):
            assert getattr(result.metrics, name) == pytest.approx(0.5), name
        assert result.metrics.faithfulness == pytest.approx(0.5)
        assert result.metrics.answer_relevancy == pytest.approx(0.5)
        # 0.5 for each quality part, 0.4 for a 3 s median against the 5 s limit.
        assert result.overall_score == pytest.approx(0.85 * 0.5 + 0.15 * 0.4)
        assert result.grade == "F"

    def test_evaluate_retrieval(self):
        """One relevant context, found first."""
        samples = [
            EvaluationSample(
                query="test query",
                retrieved_contexts=["relevant", "other", "more"],
                ground_truth_contexts=["relevant"],
                relevance_scores=[1.0, 0.5, 0.3],
            ),
        ]

        metrics = RAGEvaluator().evaluate_retrieval(samples)

        assert metrics["precision_at_k"] == pytest.approx(
            {1: 1.0, 3: 1 / 3, 5: 1 / 5, 10: 1 / 10}
        )
        assert metrics["recall_at_k"] == {1: 1.0, 3: 1.0, 5: 1.0, 10: 1.0}
        assert metrics["mrr"] == 1.0
        assert metrics["ndcg"] == pytest.approx(1.0)

    def test_mrr_uses_the_rank_of_the_first_relevant_context(self):
        samples = [
            EvaluationSample(
                query="second", retrieved_contexts=["x", "a"], ground_truth_contexts=["a"]
            ),
            EvaluationSample(
                query="absent", retrieved_contexts=["x", "y"], ground_truth_contexts=["a"]
            ),
        ]

        metrics = RAGEvaluator().evaluate_retrieval(samples)

        assert metrics["mrr"] == pytest.approx((1 / 2 + 0) / 2)

    def test_ndcg_discounts_a_high_grade_at_a_lower_rank(self):
        sample = EvaluationSample(
            query="test query",
            retrieved_contexts=["partly relevant", "best"],
            ground_truth_contexts=["best"],
            relevance_scores=[0.25, 1.0],
        )

        metrics = RAGEvaluator().evaluate_retrieval([sample])

        rank_two = 1 / math.log2(3)
        assert metrics["ndcg"] == pytest.approx(
            (0.25 + rank_two) / (1.0 + 0.25 * rank_two)
        )

    def test_ndcg_counts_a_repeated_context_only_once(self):
        sample = EvaluationSample(
            query="test query",
            retrieved_contexts=["found", "found", "other"],
            ground_truth_contexts=["found", "missing"],
        )

        metrics = RAGEvaluator().evaluate_retrieval([sample])

        assert metrics["ndcg"] == pytest.approx(1.0 / (1.0 + 1.0 / math.log2(3)))

    def test_ndcg_uses_binary_relevance_for_ungraded_contexts(self):
        """No grades, a JSON null for them, or a null for one context."""
        for scores in ([], None, [None, None]):
            sample = EvaluationSample(
                query="test query",
                retrieved_contexts=["irrelevant", "relevant"],
                ground_truth_contexts=["relevant"],
                relevance_scores=scores,
            )

            metrics = RAGEvaluator().evaluate_retrieval([sample])

            assert metrics["ndcg"] == pytest.approx(1.0 / math.log2(3)), scores

    @pytest.mark.parametrize("count", range(1, 21))
    def test_ndcg_of_a_perfect_ranking_is_exactly_one(self, count):
        """Not a rounding error above it, whatever the number of documents."""
        documents = [f"doc {i}" for i in range(count)]
        sample = EvaluationSample(
            query="test query",
            retrieved_contexts=documents,
            ground_truth_contexts=documents,
        )

        assert RAGEvaluator().evaluate_retrieval([sample])["ndcg"] == 1.0

    def test_evaluate_reads_a_json_null_as_not_given(self):
        """An exported dataset writes null for a field that it does not have."""
        fields = (
            "expected_answer",
            "actual_answer",
            "retrieved_contexts",
            "ground_truth_contexts",
            "relevance_scores",
            "latency",
            "metadata",
        )
        evaluator = RAGEvaluator()

        with_nulls = evaluator.evaluate([{"query": "q", **dict.fromkeys(fields)}])
        without = evaluator.evaluate([{"query": "q"}])

        assert with_nulls.metrics == without.metrics

    def test_generation_scores_that_need_no_reference_answer(self):
        """Faithfulness and relevancy compare the answer with its own inputs."""
        sample = EvaluationSample(
            query="What is AI?",
            actual_answer="AI is software that learns.",
            retrieved_contexts=["AI is software."],
        )

        metrics = RAGEvaluator().evaluate_generation([sample])

        # Three of the five answer words are in the context.
        assert metrics["faithfulness"] == pytest.approx(3 / 5)
        # "AI" is the one query word left after the stop words, and is answered.
        assert metrics["answer_relevancy"] == 1.0
        assert metrics["bleu"] == 0.0
        assert metrics["rouge_l"] == 0.0

    def test_reference_scores_average_only_samples_with_a_reference(self):
        samples = [
            EvaluationSample(
                query="q", expected_answer="same words", actual_answer="same words"
            ),
            EvaluationSample(query="q", actual_answer="no reference here"),
            EvaluationSample(query="q", expected_answer="never answered"),
        ]

        metrics = RAGEvaluator().evaluate_generation(samples)

        assert metrics["bleu"] == 1.0
        assert metrics["rouge_l"] == 1.0

    def test_calculate_bleu(self):
        """Unigram precision with a penalty for short answers."""
        evaluator = RAGEvaluator()
        reference = "the cat sat on the mat"

        # Five of six words match; the lengths are equal, so no penalty.
        assert evaluator._calculate_bleu(
            reference, "the cat is on the mat"
        ) == pytest.approx(5 / 6)
        # Every word matches, but two words stand in for six: exp(1 - 6/2).
        assert evaluator._calculate_bleu(reference, "the cat") == pytest.approx(
            math.exp(-2)
        )

    def test_calculate_rouge_l(self):
        """Eight of nine words are in the same order on both sides."""
        rouge = RAGEvaluator()._calculate_rouge_l(
            "the quick brown fox jumps over the lazy dog",
            "the quick brown fox leaps over the lazy dog",
        )

        assert rouge == pytest.approx(8 / 9)

    def test_calculate_faithfulness(self):
        """Four of the eight answer words are in the context."""
        faithfulness = RAGEvaluator()._calculate_faithfulness(
            "Machine learning enables systems to learn from data.",
            ["ML systems learn from data automatically."],
        )

        assert faithfulness == pytest.approx(4 / 8)

    def test_punctuation_does_not_hide_a_matching_word(self):
        evaluator = RAGEvaluator()

        assert evaluator._calculate_faithfulness("Stored data.", ["data, stored"]) == 1.0
        assert evaluator._calculate_answer_relevancy("What is AI?", "AI is new.") == 1.0

    def test_evaluate_performance(self):
        """Percentiles pick a measured latency; throughput is 1 / mean."""
        samples = [
            EvaluationSample(query="q", latency=latency)
            for latency in (3.0, 1.0, 2.5, 1.5, 2.0)
        ]

        metrics = RAGEvaluator().evaluate_performance(samples)

        assert metrics == {
            "latency_p50": 2.0,
            "latency_p95": 3.0,
            "latency_p99": 3.0,
            "throughput": 0.5,
        }

    def test_evaluate_cost(self):
        """Six words at 1.3 tokens each, at 0.002 per 1,000 tokens."""
        samples = [
            EvaluationSample(
                query="Short query",
                actual_answer="Short answer",
                retrieved_contexts=["Some context"],
            ),
        ]

        metrics = RAGEvaluator(cost_per_1k_tokens=0.002).evaluate_cost(samples)

        assert metrics["tokens_per_query"] == pytest.approx(7.8)
        assert metrics["cost_per_query"] == pytest.approx(7.8 / 1000 * 0.002)

    def test_compare_systems(self):
        """Changes beyond 5% are listed; a metric with no baseline is not."""
        baseline = EvaluationResult(
            evaluation_id="baseline",
            metrics=EvaluationMetrics(mrr=0.5, ndcg=0.8, faithfulness=0.8),
        )
        enhanced = EvaluationResult(
            evaluation_id="enhanced",
            metrics=EvaluationMetrics(
                mrr=0.6, ndcg=0.82, faithfulness=0.6, answer_relevancy=0.9
            ),
        )

        comparison = RAGEvaluator().compare_systems(baseline, enhanced)

        assert comparison.improvement_pct == pytest.approx(
            {"MRR": 20.0, "NDCG": 2.5, "Faithfulness": -25.0}
        )
        assert comparison.significant_improvements == ["MRR: +20.0%"]
        assert comparison.regressions == ["Faithfulness: -25.0%"]

    def test_evaluate_with_llm_judge_heuristic(self):
        """Without a judge, fixed heuristics stand in for one."""
        samples = [
            EvaluationSample(
                query="What is ML?",
                expected_answer="Machine learning is a subset of AI.",
                actual_answer="ML is an AI technology for learning.",
                retrieved_contexts=["ML is AI."],
            ),
        ]

        scores = RAGEvaluator(llm_judge=None).evaluate_with_llm_judge(samples)

        assert scores == pytest.approx(
            {
                "relevance": 1.0,
                "accuracy": 1 / 7,  # one shared word in order, seven on each side
                "completeness": 7 / 50,
                "coherence": 0.8,
            }
        )

    def test_evaluate_with_llm_judge_averages_its_scores(self):
        prompts = []

        def judge(prompt):
            prompts.append(prompt)
            return "1.0" if "Query: first" in prompt else "0.5"

        scores = RAGEvaluator(llm_judge=judge).evaluate_with_llm_judge(
            [EvaluationSample(query="first"), EvaluationSample(query="second")],
            criteria=["accuracy"],
        )

        assert scores == {"accuracy": 0.75}
        assert len(prompts) == 2

    def test_export_report(self, tmp_path):
        """Test exporting evaluation report."""
        evaluator = RAGEvaluator()

        result = EvaluationResult(
            evaluation_id="test_001",
            dataset_name="Test",
            num_samples=10,
            metrics=EvaluationMetrics(mrr=0.8, ndcg=0.85),
            overall_score=0.82,
            grade="B",
        )

        output_path = str(tmp_path / "report.json")
        evaluator.export_report(result, output_path)

        with open(output_path) as f:
            data = json.load(f)

        assert data["grade"] == "B"

    def test_generate_comparison_table(self):
        """The table shows each change, latency included, from the comparison."""
        evaluator = RAGEvaluator()
        comparison = evaluator.compare_systems(
            EvaluationResult(
                evaluation_id="baseline",
                metrics=EvaluationMetrics(mrr=0.5, faithfulness=0.8, latency_p50=2.0),
            ),
            EvaluationResult(
                evaluation_id="enhanced",
                metrics=EvaluationMetrics(
                    mrr=0.6, ndcg=0.7, faithfulness=0.6, latency_p50=1.5
                ),
            ),
        )

        rows = evaluator.generate_comparison_table(comparison).splitlines()

        assert rows == [
            "| Metric | Baseline | Enhanced | Change |",
            "|--------|----------|----------|--------|",
            "| MRR | 0.500 | 0.600 | +20.0% |",
            "| NDCG | 0.000 | 0.700 | n/a |",
            "| Faithfulness | 0.800 | 0.600 | -25.0% |",
            "| Answer Relevancy | 0.000 | 0.000 | n/a |",
            "| Latency P50 (s) | 2.000 | 1.500 | 25.0% faster |",
        ]

    def test_comparison_table_names_a_slower_system(self):
        evaluator = RAGEvaluator()
        comparison = evaluator.compare_systems(
            EvaluationResult("baseline", metrics=EvaluationMetrics(latency_p50=2.0)),
            EvaluationResult("enhanced", metrics=EvaluationMetrics(latency_p50=3.0)),
        )

        table = evaluator.generate_comparison_table(comparison)

        assert "| Latency P50 (s) | 2.000 | 3.000 | 50.0% slower |" in table

    def test_score_to_grade(self):
        """Test score to grade conversion."""
        evaluator = RAGEvaluator()

        assert evaluator._score_to_grade(0.95) == "A"
        assert evaluator._score_to_grade(0.85) == "B"
        assert evaluator._score_to_grade(0.75) == "C"
        assert evaluator._score_to_grade(0.65) == "D"
        assert evaluator._score_to_grade(0.55) == "F"

    def test_ndcg_never_exceeds_one(self):
        """Grades that differ only by rounding once added up to more than 1."""
        for grades in (
            [1.0, 0.1 * 7, 0.1 * 7, 0.1 * 7, 0.3, 0.1 + 0.2],
            [0.3, 0.1 + 0.2, 0.1 + 0.2, 0.1 + 0.2],
        ):
            documents = [f"doc {i}" for i in range(len(grades))]
            sample = EvaluationSample(
                query="test query",
                retrieved_contexts=documents,
                ground_truth_contexts=documents,
                relevance_scores=grades,
            )

            assert RAGEvaluator().evaluate_retrieval([sample])["ndcg"] <= 1.0


class TestMetricsDashboard:
    """Tests for MetricsDashboard class."""

    def test_dashboard_initialization(self):
        """Test dashboard initializes correctly."""
        dashboard = MetricsDashboard("Test Dashboard")

        assert dashboard.title == "Test Dashboard"
        assert len(dashboard.charts) == 0
        assert len(dashboard.tables) == 0

    def test_comparison_chart_pairs_values_by_label(self):
        """Key order may differ, and either side may lack a metric."""
        dashboard = MetricsDashboard("Test")

        dashboard.add_comparison_chart(
            "Metrics Comparison",
            baseline={"MRR": 0.6, "NDCG": 0.7, "BLEU": 0.2},
            enhanced={"NDCG": 0.9, "Recall": 0.5, "MRR": 0.8},
        )

        assert len(dashboard.charts) == 1
        assert dashboard.charts[0].title == "Metrics Comparison"
        assert dashboard.charts[0].data == {
            "labels": ["MRR", "NDCG", "BLEU", "Recall"],
            "baseline": [0.6, 0.7, 0.2, None],
            "enhanced": [0.8, 0.9, None, 0.5],
        }

    def test_add_metrics_table(self):
        """Numbers get a grade; other values do not."""
        dashboard = MetricsDashboard("Test")

        dashboard.add_metrics_table("Metrics", {"MRR": 0.82, "Model": "small"})

        assert dashboard.tables == [
            {
                "title": "Metrics",
                "rows": [
                    {"metric": "MRR", "value": 0.82, "grade": "B"},
                    {"metric": "Model", "value": "small"},
                ],
            }
        ]

    def test_add_distribution_chart(self):
        """Test adding distribution chart."""
        dashboard = MetricsDashboard("Test")

        dashboard.add_distribution_chart(
            "Grade Distribution",
            values=[45, 35, 15, 5],
            labels=["A", "B", "C", "D/F"],
            chart_type=ChartType.PIE,
        )

        assert len(dashboard.charts) == 1
        assert dashboard.charts[0].chart_type == ChartType.PIE

    def test_add_trend_chart(self):
        """Test adding trend chart."""
        dashboard = MetricsDashboard("Test")

        dashboard.add_trend_chart(
            "Performance Over Time",
            data_series={"MRR": [0.6, 0.7, 0.8], "NDCG": [0.65, 0.75, 0.85]},
            x_labels=["Week 1", "Week 2", "Week 3"],
        )

        assert len(dashboard.charts) == 1
        assert dashboard.charts[0].chart_type == ChartType.LINE

    def test_export_to_html(self, tmp_path):
        """The page holds the table, one canvas and the script that fills it."""
        dashboard = MetricsDashboard("Evaluation Dashboard")
        dashboard.add_comparison_chart(
            "Baseline vs Enhanced", baseline={"MRR": 0.65}, enhanced={"MRR": 0.82}
        )
        dashboard.add_metrics_table("Summary", {"Overall Score": 0.82, "Grade": "B"})

        output_path = tmp_path / "dashboard.html"
        dashboard.export_to_html(str(output_path))
        html = output_path.read_text(encoding="utf-8")

        assert html.startswith("<!DOCTYPE html>")
        assert "<title>Evaluation Dashboard</title>" in html
        assert "<td>Overall Score</td>" in html
        assert "<td>0.8200</td>" in html
        canvas_id = re.search(r'<canvas id="(chart_\d+)">', html).group(1)
        assert f"document.getElementById('{canvas_id}')" in html
        assert 'labels: ["MRR"]' in html

    def test_html_export_escapes_names_and_values(self):
        """Dataset names and document text must not become markup or script."""
        attack = "</script><img src=x onerror=alert(1)>"
        dashboard = MetricsDashboard(attack)
        dashboard.add_comparison_chart(attack, {attack: 0.1}, {attack: 0.2})
        dashboard.add_distribution_chart(attack, [1.0], labels=[attack])
        dashboard.add_trend_chart(attack, {attack: [0.1]}, x_labels=[attack])
        dashboard.add_metrics_table(attack, {attack: attack})

        html = dashboard._generate_html()

        tags = []
        parser = HTMLParser()
        parser.handle_starttag = lambda tag, attrs: tags.append(tag)
        parser.feed(html)
        assert "img" not in tags
        assert tags.count("script") == 2  # the Chart.js include and our own
        # Escaped for HTML, not changed: a JSON reader still sees the original.
        labels = re.search(r"labels: (\[.*\]),", html).group(1)
        assert json.loads(labels) == [attack]
        # Browsers also end the element at "</script " and "</script/".
        assert "<" not in labels

    def test_bar_chart_does_not_cut_off_values_above_one(self):
        """Latencies and costs are not on a 0 to 1 scale."""
        dashboard = MetricsDashboard("Test")
        dashboard.add_comparison_chart("Latency", {"P95": 2.8}, {"P95": 1.9})

        script = dashboard._generate_chart_scripts()

        assert "2.8" in script
        assert "beginAtZero: true" in script
        assert not re.search(r"\bmax:", script)

    def test_generate_markdown_report(self):
        """Every row shows its own values, with a dash for a missing one."""
        dashboard = MetricsDashboard("Test Dashboard")
        dashboard.add_metrics_table("Metrics", {"MRR": 0.82, "Model": "small"})
        dashboard.add_comparison_chart(
            "Comparison",
            baseline={"MRR": 0.5, "NDCG": 0.8, "BLEU": 0.0, "Recall": 0.4},
            enhanced={"NDCG": 0.6, "MRR": 0.6, "BLEU": 0.3},
        )

        lines = dashboard.generate_markdown_report().splitlines()

        assert lines[0] == "# Test Dashboard"
        assert "| MRR | 0.8200 | B |" in lines
        assert "| Model | small | - |" in lines
        at = lines.index("## Comparison")
        assert lines[at + 4 : at + 8] == [
            "| MRR | 0.500 | 0.600 | +20.0% |",
            "| NDCG | 0.800 | 0.600 | -25.0% |",
            "| BLEU | 0.000 | 0.300 | n/a |",
            "| Recall | 0.400 | - | n/a |",
        ]

    def test_value_to_grade(self):
        """Test value to grade conversion."""
        dashboard = MetricsDashboard("Test")

        assert dashboard._value_to_grade(0.95) == "A"
        assert dashboard._value_to_grade(0.85) == "B"
        assert dashboard._value_to_grade(0.75) == "C"
        assert dashboard._value_to_grade(0.65) == "D"
        assert dashboard._value_to_grade(0.55) == "F"


class TestEvaluationMetrics:
    """Tests for EvaluationMetrics dataclass."""

    def test_metrics_creation(self):
        """Test creating metrics."""
        metrics = EvaluationMetrics(
            mrr=0.82,
            ndcg=0.85,
            faithfulness=0.89,
            answer_relevancy=0.84,
            latency_p50=1.2,
        )

        assert metrics.mrr == 0.82
        assert metrics.latency_p50 == 1.2

    def test_overall_score(self):
        """0.8 in every part, latency included: 1 s of the 5 s limit."""
        metrics = EvaluationMetrics(
            mrr=0.8,
            ndcg=0.8,
            faithfulness=0.8,
            answer_relevancy=0.8,
            context_precision=0.8,
            latency_p50=1.0,
        )

        assert metrics.overall_score == pytest.approx(0.8)

    def test_to_dict(self):
        """Test converting to dictionary."""
        metrics = EvaluationMetrics(mrr=0.82, ndcg=0.85)

        d = metrics.to_dict()

        assert d["mrr"] == 0.82
        assert d["ndcg"] == 0.85


class TestEvaluationResult:
    """Tests for EvaluationResult dataclass."""

    def test_result_creation(self):
        """Test creating result."""
        result = EvaluationResult(
            evaluation_id="eval_001",
            dataset_name="Test Set",
            num_samples=100,
            overall_score=0.82,
            grade="B",
        )

        assert result.evaluation_id == "eval_001"
        assert result.grade == "B"

    def test_to_dict(self):
        """Test converting to dictionary."""
        result = EvaluationResult(
            evaluation_id="eval_001",
            dataset_name="Test",
            num_samples=50,
            overall_score=0.85,
            grade="B",
        )

        d = result.to_dict()

        assert d["evaluation_id"] == "eval_001"
        assert d["overall_score"] == 0.85
