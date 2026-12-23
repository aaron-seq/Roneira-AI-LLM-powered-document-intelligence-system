"""
Tests for Ontology Module

Unit tests for Task 3: Prompt & Ontology Creation
"""

import json

from research.ontology import (
    KnowledgeOntology,
    NodeType,
    OntologyNode,
    OntologyRelation,
    RelationType,
)


class TestKnowledgeOntology:
    """Tests for KnowledgeOntology class."""

    def test_ontology_initialization(self):
        """Every core concept exists once, under its category."""
        ontology = KnowledgeOntology("test")

        assert ontology.name == "test"
        for category, data in KnowledgeOntology.CORE_CONCEPTS.items():
            node = ontology.get_node_by_name(category)
            children = [child.name for child in ontology.get_children(node.node_id)]
            assert children == data["children"]
        assert len(ontology.nodes) == 3 + 4 + 5 + 5
        assert len(ontology.relations) == 4 + 5 + 5

    def test_ontology_initialization_without_core(self):
        """Test ontology without core concepts."""
        ontology = KnowledgeOntology("test", auto_init_core=False)

        assert ontology.name == "test"
        assert len(ontology.nodes) == 0

    def test_add_node(self):
        """Test adding a node."""
        ontology = KnowledgeOntology("test", auto_init_core=False)

        node = ontology.add_node(
            name="Test Concept",
            node_type=NodeType.CONCEPT,
            description="A test concept",
        )

        assert node.name == "Test Concept"
        assert node.node_type == NodeType.CONCEPT
        assert node.node_id in ontology.nodes

    def test_add_entity(self):
        """Test adding an entity."""
        ontology = KnowledgeOntology("test", auto_init_core=False)

        entity = ontology.add_entity(
            name="Machine Learning",
            description="ML subset of AI",
        )

        assert entity.node_type == NodeType.ENTITY

    def test_add_concept(self):
        """Test adding a concept with parent."""
        ontology = KnowledgeOntology("test", auto_init_core=False)

        parent = ontology.add_category("Technology", "Tech category")
        child = ontology.add_concept(
            "AI", "Artificial Intelligence", parent_name="Technology"
        )

        assert child.parent_id == parent.node_id

    def test_get_node(self):
        """Test getting node by ID."""
        ontology = KnowledgeOntology("test", auto_init_core=False)

        node = ontology.add_entity("Test", "Description")
        retrieved = ontology.get_node(node.node_id)

        assert retrieved == node
        assert ontology.get_node("nonexistent") is None

    def test_get_node_by_name(self):
        """Test getting node by name."""
        ontology = KnowledgeOntology("test", auto_init_core=False)

        ontology.add_entity("Machine Learning", "ML")
        node = ontology.get_node_by_name("machine learning")  # Case insensitive

        assert node is not None
        assert node.name == "Machine Learning"

    def test_update_node(self):
        """A changed name, alias or parent is found under its new value."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        root = ontology.add_category("Root")
        node = ontology.add_node("Old", NodeType.ENTITY, "Before", aliases=["O"])

        updated = ontology.update_node(
            node.node_id,
            description="After",
            name="New",
            aliases=["N"],
            parent_id=root.node_id,
        )

        assert updated is node
        assert node.description == "After"
        assert ontology.get_node_by_name("new") is node
        assert ontology.get_node_by_name("n") is node
        assert ontology.get_node_by_name("old") is None
        assert ontology.get_node_by_name("o") is None
        assert ontology.get_children(root.node_id) == [node]
        assert ontology.update_node("nonexistent", name="x") is None

    def test_remove_node(self):
        """Removing a node also removes its relations and all of its names."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        ml = ontology.add_node("Machine Learning", NodeType.ENTITY, aliases=["ML"])
        ai = ontology.add_entity("AI", "Artificial Intelligence")
        relation = ontology.add_relation(
            ml.node_id, ai.node_id, RelationType.RELATES_TO, bidirectional=True
        )

        assert ontology.remove_node(ml.node_id)

        assert list(ontology.nodes) == [ai.node_id]
        assert ontology.get_relation(relation.relation_id) is None
        assert ontology.get_relations_from(ai.node_id) == []
        assert ontology.get_node_by_name("ML") is None
        assert set(ontology._name_index) == {"ai"}
        assert not any(ontology._relations_from.values())
        assert not any(ontology._relations_to.values())
        assert not ontology.remove_node("nonexistent")

    def test_remove_node_keeps_a_name_that_another_node_uses(self):
        ontology = KnowledgeOntology("test", auto_init_core=False)
        first = ontology.add_entity("Python", "The snake")
        second = ontology.add_entity("Python", "The language")

        ontology.remove_node(first.node_id)

        assert ontology.get_node_by_name("python") is second

    def test_remove_node_turns_its_children_into_roots(self):
        """A child must not point at a parent that is gone."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        ontology.add_category("Technology")
        ai = ontology.add_concept("AI", parent_name="Technology")
        ontology.add_concept("ML", parent_name="AI")
        assert ontology.get_statistics().max_depth == 3

        ontology.remove_node(ontology.get_node_by_name("Technology").node_id)

        assert ai.parent_id is None
        assert ontology.get_statistics().max_depth == 2
        assert [n.name for n in ontology.get_children(ai.node_id)] == ["ML"]

    def test_remove_relation_clears_both_directions(self):
        ontology = KnowledgeOntology("test", auto_init_core=False)
        a = ontology.add_entity("A")
        b = ontology.add_entity("B")
        relation = ontology.add_relation(
            a.node_id, b.node_id, RelationType.SYNONYM, bidirectional=True
        )
        assert ontology.get_relations_from(b.node_id) == [relation]

        assert ontology.remove_relation(relation.relation_id)

        assert not any(ontology._relations_from.values())
        assert not any(ontology._relations_to.values())
        assert not ontology.remove_relation(relation.relation_id)

    def test_add_relation(self):
        """Test adding a relation."""
        ontology = KnowledgeOntology("test", auto_init_core=False)

        ml = ontology.add_entity("Machine Learning", "ML")
        ai = ontology.add_entity("Artificial Intelligence", "AI")

        relation = ontology.add_relation(
            source_id=ml.node_id,
            target_id=ai.node_id,
            relation_type=RelationType.IS_A,
        )

        assert relation.source_id == ml.node_id
        assert relation.target_id == ai.node_id
        assert relation.relation_type == RelationType.IS_A

    def test_get_relations_from(self):
        """Test getting relations from a node."""
        ontology = KnowledgeOntology("test", auto_init_core=False)

        ml = ontology.add_entity("Machine Learning", "ML")
        ai = ontology.add_entity("Artificial Intelligence", "AI")
        ontology.add_relation(ml.node_id, ai.node_id, RelationType.IS_A)

        relations = ontology.get_relations_from(ml.node_id)

        assert len(relations) == 1
        assert relations[0].target_id == ai.node_id

    def test_get_relations_to(self):
        """Test getting relations to a node."""
        ontology = KnowledgeOntology("test", auto_init_core=False)

        ml = ontology.add_entity("Machine Learning", "ML")
        ai = ontology.add_entity("Artificial Intelligence", "AI")
        ontology.add_relation(ml.node_id, ai.node_id, RelationType.IS_A)

        relations = ontology.get_relations_to(ai.node_id)

        assert len(relations) == 1
        assert relations[0].source_id == ml.node_id

    def test_get_children(self):
        """Direct children only, in the order they were added."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        parent = ontology.add_category("Technology", "Tech")
        ontology.add_concept("AI", "AI", parent_name="Technology")
        ontology.add_concept("Web", "Web", parent_name="Technology")
        ontology.add_concept("ML", "ML", parent_name="AI")

        children = ontology.get_children(parent.node_id)

        assert [child.name for child in children] == ["AI", "Web"]

    def test_get_hierarchy(self):
        """The tree nests children and stops at the depth asked for."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        root = ontology.add_category("Root", "Root node")
        child = ontology.add_node("Child", NodeType.CONCEPT, parent_id=root.node_id)
        leaf = ontology.add_node("Leaf", NodeType.ENTITY, parent_id=child.node_id)

        assert ontology.get_hierarchy("root") == {
            "id": root.node_id,
            "name": "Root",
            "type": "category",
            "description": "Root node",
            "children": [
                {
                    "id": child.node_id,
                    "name": "Child",
                    "type": "concept",
                    "description": "",
                    "children": [
                        {
                            "id": leaf.node_id,
                            "name": "Leaf",
                            "type": "entity",
                            "description": "",
                            "children": [],
                        }
                    ],
                }
            ],
        }
        assert ontology.get_hierarchy("root", max_depth=1)["children"] == [
            {"name": "Child", "truncated": True}
        ]
        assert ontology.get_hierarchy("unknown") == {}

    def test_find_related_concepts(self):
        """Both directions count, up to the depth and types asked for."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        ml = ontology.add_entity("Machine Learning", "ML")
        ai = ontology.add_entity("Artificial Intelligence", "AI")
        dl = ontology.add_entity("Deep Learning", "DL")
        cnn = ontology.add_entity("CNN", "Convolutional network")
        ontology.add_relation(ml.node_id, ai.node_id, RelationType.IS_A)
        ontology.add_relation(dl.node_id, ml.node_id, RelationType.IS_A)
        ontology.add_relation(cnn.node_id, dl.node_id, RelationType.PART_OF)

        def names(**options):
            found = ontology.find_related_concepts("machine learning", **options)
            return [node.name for node in found]

        assert names(depth=1) == ["Artificial Intelligence", "Deep Learning"]
        assert names(depth=2) == ["Artificial Intelligence", "Deep Learning", "CNN"]
        assert names(depth=2, relation_types=[RelationType.PART_OF]) == []

    def test_find_path(self):
        """The shortest path wins, and an unconnected node has none."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        nodes = {name: ontology.add_entity(name) for name in "ABCDE"}
        for source, target in ("AB", "BC", "CD", "AD"):
            ontology.add_relation(
                nodes[source].node_id, nodes[target].node_id, RelationType.RELATES_TO
            )

        assert [n.name for n in ontology.find_path("A", "C")] == ["A", "B", "C"]
        assert [n.name for n in ontology.find_path("D", "A")] == ["D", "A"]
        assert ontology.find_path("A", "E") is None

    def test_get_context_for_concept(self):
        """The text gives the concept, its properties and its relations."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        ml = ontology.add_entity("Machine Learning", "Learns from data", {"since": 1959})
        ai = ontology.add_entity("AI", "Thinks")
        ontology.add_relation(ml.node_id, ai.node_id, RelationType.IS_A)

        assert ontology.get_context_for_concept("Machine Learning").splitlines() == [
            "Machine Learning: Learns from data",
            "  - since: 1959",
            "",
            "Related concepts:",
            "  - AI (is_a): Thinks",
        ]
        assert ontology.get_context_for_concept("unknown") == ""

    def test_get_statistics(self):
        """Counts by type, depth of the tree and relations per node."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        root = ontology.add_category("Root")
        child = ontology.add_concept("Child", parent_name="Root")
        ontology.add_concept("Leaf", parent_name="Child")
        ontology.add_entity("Loose")
        ontology.add_relation(child.node_id, root.node_id, RelationType.IS_A)

        assert ontology.get_statistics().to_dict() == {
            "total_nodes": 4,
            "total_relations": 1,
            "nodes_by_type": {"category": 1, "concept": 2, "entity": 1},
            "relations_by_type": {"is_a": 1},
            "max_depth": 3,
            "avg_relations_per_node": 0.25,
        }

    def test_a_cycle_in_the_hierarchy_ends(self, tmp_path):
        """A file, or an edited node, can make two nodes each other's parent."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        root = ontology.add_category("Root")
        child = ontology.add_concept("Child", parent_name="Root")
        ontology.add_concept("Leaf", parent_name="Child")
        ontology.update_node(root.node_id, parent_id=child.node_id)
        path = str(tmp_path / "cycle.json")
        ontology.export_json(path)

        for candidate in (ontology, KnowledgeOntology.from_json(path)):
            tree = candidate.get_hierarchy("Root", max_depth=5000)
            below = {c["name"]: c for c in tree["children"][0]["children"]}
            assert set(below) == {"Root", "Leaf"}
            assert below["Root"] == {"name": "Root", "truncated": True}
            assert below["Leaf"]["children"] == []
            # No node is a root any more, so the tree has no depth.
            assert candidate.get_statistics().max_depth == 0

    def test_depth_of_a_node_listed_twice_with_a_cycle(self, tmp_path):
        """The second entry wins, and leaves the first one's parent link behind."""
        nodes = [("a", "b"), ("b", "a"), ("a", None)]
        path = tmp_path / "duplicate.json"
        path.write_text(
            json.dumps(
                {
                    "nodes": [
                        {
                            "node_id": node_id,
                            "name": node_id,
                            "node_type": "concept",
                            "parent_id": parent_id,
                        }
                        for node_id, parent_id in nodes
                    ]
                }
            )
        )

        assert KnowledgeOntology.from_json(str(path)).get_statistics().max_depth == 2

    def test_depth_of_a_very_deep_tree(self):
        """Deeper than Python's recursion limit."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        parent_id = None
        for i in range(3000):
            node = ontology.add_node(f"n{i}", NodeType.CONCEPT, parent_id=parent_id)
            parent_id = node.node_id

        assert ontology.get_statistics().max_depth == 3000

    def test_export_json(self, tmp_path):
        """Test exporting to JSON."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        ontology.add_entity("Test", "Description")

        output_path = str(tmp_path / "ontology.json")
        ontology.export_json(output_path)

        with open(output_path) as f:
            data = json.load(f)

        assert data["name"] == "test"
        assert len(data["nodes"]) == 1

    def test_export_rdf(self):
        """One class per node and one triple per relation."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        ml = ontology.add_entity("Machine Learning", "ML")
        ai = ontology.add_entity("AI", "Broad field")
        ontology.add_relation(ml.node_id, ai.node_id, RelationType.IS_A)

        lines = ontology.export_rdf().splitlines()

        assert "@prefix : <http://example.org/test#> ." in lines
        at = lines.index(":Machine_Learning a owl:Class ;")
        assert lines[at + 1] == '    rdfs:label "Machine Learning" ;'
        assert lines[at + 2] == '    rdfs:comment "ML" .'
        assert lines[-1] == ":Machine_Learning :isa :AI ."

    def test_visualize_dot(self):
        """One box per node, and a dashed edge for a weak relation."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        ml = ontology.add_entity("ML")
        ai = ontology.add_entity("AI")
        ontology.add_relation(ml.node_id, ai.node_id, RelationType.IS_A)
        ontology.add_relation(
            ai.node_id, ml.node_id, RelationType.CONTAINS, confidence=0.5
        )

        dot = ontology.visualize_dot()

        assert dot.startswith("digraph Ontology {")
        assert dot.count("fillcolor=lightyellow") == 2
        assert f'"{ml.node_id}" -> "{ai.node_id}" [label="is_a", style=solid];' in dot
        assert (
            f'"{ai.node_id}" -> "{ml.node_id}" [label="contains", style=dashed];' in dot
        )

    def test_visualize_mermaid(self):
        """Categories, concepts and entities get different shapes."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        tech = ontology.add_category("Tech")
        ai = ontology.add_concept("AI", parent_name="Tech")
        bot = ontology.add_entity("Bot")
        ontology.add_relation(ai.node_id, tech.node_id, RelationType.PART_OF)

        assert ontology.visualize_mermaid().splitlines() == [
            "```mermaid",
            "graph TD",
            f'    {tech.node_id}["Tech"]',
            f'    {ai.node_id}("AI")',
            f'    {bot.node_id}{{"Bot"}}',
            f"    {ai.node_id} -.->|part_of| {tech.node_id}",
            "```",
        ]

    def test_from_json_restores_every_way_to_find_a_node(self, tmp_path):
        """Names, aliases, the tree and both directions of a relation."""
        ontology = KnowledgeOntology("test", auto_init_core=False)
        tech = ontology.add_category("Technology")
        ml = ontology.add_node(
            "Machine Learning", NodeType.CONCEPT, parent_id=tech.node_id, aliases=["ML"]
        )
        stats = ontology.add_entity("Statistics")
        relation = ontology.add_relation(
            ml.node_id, stats.node_id, RelationType.RELATES_TO, bidirectional=True
        )
        output_path = str(tmp_path / "ontology.json")
        ontology.export_json(output_path)

        loaded = KnowledgeOntology.from_json(output_path)

        assert loaded.name == "test"
        assert loaded.nodes == ontology.nodes
        assert loaded.relations == ontology.relations
        assert loaded.get_node_by_name("machine learning") == ml
        assert loaded.get_node_by_name("ml") == ml
        assert loaded.get_children(tech.node_id) == [ml]
        for node in (ml, stats):
            assert loaded.get_relations_from(node.node_id) == [relation]
            assert loaded.get_relations_to(node.node_id) == [relation]


class TestOntologyNode:
    """Tests for OntologyNode dataclass."""

    def test_node_creation(self):
        """Test creating a node."""
        node = OntologyNode(
            node_id="test_001",
            name="Test Node",
            node_type=NodeType.ENTITY,
            description="A test node",
        )

        assert node.node_id == "test_001"
        assert node.node_type == NodeType.ENTITY

    def test_to_dict(self):
        """Test converting to dictionary."""
        node = OntologyNode(
            node_id="test_001",
            name="Test Node",
            node_type=NodeType.CONCEPT,
            description="A test node",
        )

        d = node.to_dict()

        assert d["node_type"] == "concept"

    def test_from_dict(self):
        """Test creating from dictionary."""
        d = {
            "node_id": "test_001",
            "name": "Test Node",
            "node_type": "entity",
            "description": "A test node",
            "properties": {},
            "parent_id": None,
            "aliases": [],
            "created_at": "2024-01-01",
        }

        node = OntologyNode.from_dict(d)

        assert node.node_type == NodeType.ENTITY


class TestOntologyRelation:
    """Tests for OntologyRelation dataclass."""

    def test_relation_creation(self):
        """Test creating a relation."""
        relation = OntologyRelation(
            relation_id="rel_001",
            source_id="src_001",
            target_id="tgt_001",
            relation_type=RelationType.IS_A,
        )

        assert relation.relation_type == RelationType.IS_A
        assert relation.confidence == 1.0

    def test_to_dict(self):
        """Test converting to dictionary."""
        relation = OntologyRelation(
            relation_id="rel_001",
            source_id="src_001",
            target_id="tgt_001",
            relation_type=RelationType.PART_OF,
        )

        d = relation.to_dict()

        assert d["relation_type"] == "part_of"
