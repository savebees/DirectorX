from __future__ import annotations

from directorx.core.models import HierarchySearchHit, SceneInspection, SceneSearchHit

from .store import SceneSearchStore


class SceneSearchTools:
    """Narrow, typed tools exposed to Storyboard and Grounding agents."""

    def __init__(self, store: SceneSearchStore) -> None:
        self.store = store

    async def search_scenes(
        self,
        query: str,
        *,
        limit: int = 8,
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> list[SceneSearchHit]:
        """Find visually or narratively relevant scenes within optional time bounds."""
        return await self.store.search(
            query,
            limit=limit,
            start_s=start_s,
            end_s=end_s,
        )

    async def search_dialogue(
        self,
        query: str,
        *,
        limit: int = 8,
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> list[SceneSearchHit]:
        """Search only spoken dialogue/subtitles and return the containing scenes."""
        return await self.store.search(
            query,
            limit=limit,
            dialogue_only=True,
            start_s=start_s,
            end_s=end_s,
        )

    async def search_hierarchy(
        self,
        query: str,
        *,
        node_type: str | None = None,
        parent_id: str | None = None,
        limit: int = 8,
    ) -> list[HierarchySearchHit]:
        """Find relevant acts or sequences before searching exact scenes."""
        return await self.store.search_hierarchy(
            query, node_type=node_type, parent_id=parent_id, limit=limit
        )

    def inspect_scene(self, scene_id: str) -> SceneInspection:
        """Return full scene metadata plus adjacent scene identifiers.

        For merged multi-source indexes, neighbors stay within the same source
        video so local timestamps are never read as if they were contiguous.
        """
        inspection = self.store.inspect(scene_id)
        source = inspection.scene.source_video
        if source is None:
            return inspection
        scenes = _all_index_scenes(self.store.path)
        ordered = [
            scene
            for scene in sorted(
                scenes,
                key=lambda item: (item.source_range.start_s, item.id),
            )
            if (scene.source_video or source) == source
        ]
        position = next(
            (index for index, scene in enumerate(ordered) if scene.id == scene_id),
            None,
        )
        if position is None:
            return inspection
        return SceneInspection(
            scene=inspection.scene,
            previous_scene_id=ordered[position - 1].id if position > 0 else None,
            next_scene_id=(
                ordered[position + 1].id if position + 1 < len(ordered) else None
            ),
        )


def _all_index_scenes(path):
    import sqlite3

    from directorx.core.models import Scene

    with sqlite3.connect(path) as connection:
        rows = connection.execute("SELECT scene_json FROM scenes").fetchall()
    return [Scene.model_validate_json(row[0]) for row in rows]
