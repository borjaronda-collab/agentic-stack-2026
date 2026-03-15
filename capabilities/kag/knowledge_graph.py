"""
Knowledge Graph: Structured knowledge representation for KAG pipelines.

Implements an in-memory knowledge graph with entity management, relationship
traversal, multi-hop reasoning, and LLM-powered knowledge extraction.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class Entity:
    """A node in the knowledge graph."""

    entity_id: str
    name: str
    entity_type: str
    properties: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def __hash__(self) -> int:
        return hash(self.entity_id)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Entity):
            return self.entity_id == other.entity_id
        return False


@dataclass
class Relationship:
    """A directed edge between two entities."""

    source_id: str
    target_id: str
    relation_type: str
    properties: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    @property
    def edge_id(self) -> str:
        return f"{self.source_id}--{self.relation_type}-->{self.target_id}"


@dataclass
class GraphPath:
    """A path through the knowledge graph."""

    entities: list[Entity]
    relationships: list[Relationship]

    @property
    def length(self) -> int:
        return len(self.relationships)

    def to_natural_language(self) -> str:
        """Convert path to human-readable description."""
        if not self.entities:
            return "Empty path"
        parts = [self.entities[0].name]
        for rel, entity in zip(self.relationships, self.entities[1:]):
            parts.append(f"--[{rel.relation_type}]-->")
            parts.append(entity.name)
        return " ".join(parts)


class KnowledgeGraph:
    """
    In-memory knowledge graph with multi-hop traversal,
    BFS/DFS path finding, and context generation for KAG.
    """

    def __init__(self) -> None:
        self._entities: dict[str, Entity] = {}
        self._relationships: list[Relationship] = []
        self._outgoing: dict[str, list[Relationship]] = defaultdict(list)
        self._incoming: dict[str, list[Relationship]] = defaultdict(list)
        self._type_index: dict[str, set[str]] = defaultdict(set)
        self._name_index: dict[str, str] = {}  # name -> entity_id

    # ------------------------------------------------------------------ #
    # Entity management                                                    #
    # ------------------------------------------------------------------ #

    def add_entity(self, entity: Entity) -> Entity:
        """Add or update an entity in the graph."""
        self._entities[entity.entity_id] = entity
        self._type_index[entity.entity_type].add(entity.entity_id)
        self._name_index[entity.name.lower()] = entity.entity_id
        return entity

    def get_entity(self, entity_id: str) -> Entity | None:
        return self._entities.get(entity_id)

    def find_entity_by_name(self, name: str) -> Entity | None:
        entity_id = self._name_index.get(name.lower())
        return self._entities.get(entity_id) if entity_id else None

    def get_entities_by_type(self, entity_type: str) -> list[Entity]:
        return [self._entities[eid] for eid in self._type_index.get(entity_type, set())]

    def delete_entity(self, entity_id: str) -> bool:
        if entity_id not in self._entities:
            return False
        entity = self._entities.pop(entity_id)
        self._type_index[entity.entity_type].discard(entity_id)
        self._name_index.pop(entity.name.lower(), None)
        # Remove associated relationships
        self._relationships = [
            r for r in self._relationships
            if r.source_id != entity_id and r.target_id != entity_id
        ]
        self._outgoing.pop(entity_id, None)
        self._incoming.pop(entity_id, None)
        return True

    # ------------------------------------------------------------------ #
    # Relationship management                                              #
    # ------------------------------------------------------------------ #

    def add_relationship(self, relationship: Relationship) -> Relationship:
        """Add a relationship between two entities."""
        if relationship.source_id not in self._entities:
            raise ValueError(f"Source entity '{relationship.source_id}' not found")
        if relationship.target_id not in self._entities:
            raise ValueError(f"Target entity '{relationship.target_id}' not found")

        # Avoid duplicate relationships
        existing = self._outgoing[relationship.source_id]
        for r in existing:
            if r.target_id == relationship.target_id and r.relation_type == relationship.relation_type:
                return r  # Already exists

        self._relationships.append(relationship)
        self._outgoing[relationship.source_id].append(relationship)
        self._incoming[relationship.target_id].append(relationship)
        return relationship

    def get_neighbors(
        self,
        entity_id: str,
        relation_types: list[str] | None = None,
        direction: str = "outgoing",
    ) -> list[tuple[Entity, Relationship]]:
        """Get neighboring entities with their relationships."""
        if direction == "outgoing":
            rels = self._outgoing.get(entity_id, [])
            neighbor_id_attr = "target_id"
        elif direction == "incoming":
            rels = self._incoming.get(entity_id, [])
            neighbor_id_attr = "source_id"
        else:
            raise ValueError("direction must be 'outgoing' or 'incoming'")

        if relation_types:
            rels = [r for r in rels if r.relation_type in relation_types]

        result = []
        for rel in rels:
            neighbor_id = getattr(rel, neighbor_id_attr)
            neighbor = self._entities.get(neighbor_id)
            if neighbor:
                result.append((neighbor, rel))
        return result

    # ------------------------------------------------------------------ #
    # Graph traversal                                                      #
    # ------------------------------------------------------------------ #

    def find_path_bfs(
        self,
        source_id: str,
        target_id: str,
        max_depth: int = 4,
        relation_types: list[str] | None = None,
    ) -> GraphPath | None:
        """Find shortest path between two entities using BFS."""
        if source_id == target_id:
            entity = self._entities.get(source_id)
            return GraphPath(entities=[entity] if entity else [], relationships=[])

        visited: set[str] = {source_id}
        queue: deque[tuple[str, list[Entity], list[Relationship]]] = deque()

        source = self._entities.get(source_id)
        if not source:
            return None

        queue.append((source_id, [source], []))

        while queue:
            current_id, path_entities, path_rels = queue.popleft()

            if len(path_rels) >= max_depth:
                continue

            for neighbor, rel in self.get_neighbors(current_id, relation_types):
                if neighbor.entity_id == target_id:
                    return GraphPath(
                        entities=path_entities + [neighbor],
                        relationships=path_rels + [rel],
                    )

                if neighbor.entity_id not in visited:
                    visited.add(neighbor.entity_id)
                    queue.append((
                        neighbor.entity_id,
                        path_entities + [neighbor],
                        path_rels + [rel],
                    ))

        return None

    def multi_hop_query(
        self,
        start_id: str,
        hops: int = 2,
        relation_types: list[str] | None = None,
    ) -> list[GraphPath]:
        """Find all reachable entities within N hops."""
        paths: list[GraphPath] = []
        start_entity = self._entities.get(start_id)
        if not start_entity:
            return paths

        queue: deque[tuple[str, list[Entity], list[Relationship]]] = deque()
        queue.append((start_id, [start_entity], []))

        while queue:
            current_id, path_entities, path_rels = queue.popleft()

            if len(path_rels) > 0:
                paths.append(GraphPath(entities=list(path_entities), relationships=list(path_rels)))

            if len(path_rels) >= hops:
                continue

            visited_in_path = {e.entity_id for e in path_entities}
            for neighbor, rel in self.get_neighbors(current_id, relation_types):
                if neighbor.entity_id not in visited_in_path:
                    queue.append((
                        neighbor.entity_id,
                        path_entities + [neighbor],
                        path_rels + [rel],
                    ))

        return paths

    # ------------------------------------------------------------------ #
    # Knowledge extraction for LLM                                         #
    # ------------------------------------------------------------------ #

    def get_context_for_entity(self, entity_id: str, depth: int = 2) -> str:
        """Generate a natural language context block about an entity."""
        entity = self._entities.get(entity_id)
        if not entity:
            return f"Entity '{entity_id}' not found in knowledge graph."

        lines = [f"Entity: {entity.name} (type: {entity.entity_type})"]

        if entity.properties:
            for k, v in entity.properties.items():
                lines.append(f"  - {k}: {v}")

        paths = self.multi_hop_query(entity_id, hops=depth)
        if paths:
            lines.append("\nRelationships:")
            seen: set[str] = set()
            for path in paths[:10]:  # Limit output
                nl = path.to_natural_language()
                if nl not in seen:
                    lines.append(f"  {nl}")
                    seen.add(nl)

        return "\n".join(lines)

    def search_entities(self, query: str) -> list[Entity]:
        """Simple text-based entity search."""
        q = query.lower()
        return [
            e for e in self._entities.values()
            if q in e.name.lower() or q in e.entity_type.lower()
            or any(q in str(v).lower() for v in e.properties.values())
        ]

    # ------------------------------------------------------------------ #
    # Statistics                                                           #
    # ------------------------------------------------------------------ #

    @property
    def entity_count(self) -> int:
        return len(self._entities)

    @property
    def relationship_count(self) -> int:
        return len(self._relationships)

    def stats(self) -> dict[str, Any]:
        type_counts = {t: len(ids) for t, ids in self._type_index.items()}
        rel_type_counts: dict[str, int] = defaultdict(int)
        for rel in self._relationships:
            rel_type_counts[rel.relation_type] += 1

        return {
            "entities": self.entity_count,
            "relationships": self.relationship_count,
            "entity_types": type_counts,
            "relationship_types": dict(rel_type_counts),
        }

    def to_json(self) -> str:
        """Serialize the graph to JSON."""
        return json.dumps({
            "entities": [
                {"id": e.entity_id, "name": e.name, "type": e.entity_type,
                 "properties": e.properties}
                for e in self._entities.values()
            ],
            "relationships": [
                {"source": r.source_id, "target": r.target_id,
                 "type": r.relation_type, "confidence": r.confidence}
                for r in self._relationships
            ],
        }, indent=2)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    kg = KnowledgeGraph()

    # Add entities
    for name, etype, props in [
        ("LangGraph", "Framework", {"language": "Python", "paradigm": "Graph-based"}),
        ("LangChain", "Framework", {"language": "Python", "paradigm": "Chain-based"}),
        ("OpenAI", "Company", {"founded": "2015", "products": "GPT-4, DALL-E"}),
        ("GPT-4", "Model", {"type": "LLM", "context_window": "128k"}),
        ("StateGraph", "Component", {"belongs_to": "LangGraph"}),
        ("Multi-Agent", "Concept", {"description": "Multiple cooperating AI agents"}),
    ]:
        kg.add_entity(Entity(entity_id=name.lower().replace(" ", "_").replace("-", "_"),
                             name=name, entity_type=etype, properties=props))

    # Add relationships
    for src, rel_type, tgt in [
        ("langgraph", "BUILT_ON", "langchain"),
        ("langgraph", "USES", "gpt_4"),
        ("openai", "CREATED", "gpt_4"),
        ("langgraph", "ENABLES", "multi_agent"),
        ("stategraph", "PART_OF", "langgraph"),
    ]:
        try:
            kg.add_relationship(Relationship(
                source_id=src, target_id=tgt, relation_type=rel_type
            ))
        except ValueError as e:
            print(f"Skipping: {e}")

    print("Graph Stats:", json.dumps(kg.stats(), indent=2))

    path = kg.find_path_bfs("langgraph", "gpt_4")
    if path:
        print(f"\nPath: {path.to_natural_language()}")

    print(f"\nContext for LangGraph:\n{kg.get_context_for_entity('langgraph')}")
