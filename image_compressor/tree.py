"""Quadtree implementation for image compression.

The tree recursively splits an image region into four quadrants while the region
contains enough color variation. This module is intentionally independent from
image I/O so it can be reused and tested separately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Sequence, Tuple

Color = Tuple[int, int, int]


@dataclass(frozen=True)
class Point:
    """A 2D point in image coordinates (x, y)."""

    x: float
    y: float

    def as_tuple(self) -> Tuple[float, float]:
        """Return point as ``(x, y)`` tuple."""
        return (self.x, self.y)


@dataclass(frozen=True)
class Rect:
    """Axis-aligned rectangle defined by its top-left corner and size."""

    x: int
    y: int
    width: int
    height: int

    def contains(self, point: Point) -> bool:
        """Check whether a point lies inside the rectangle (inclusive-exclusive)."""
        return (
            self.x <= point.x < self.x + self.width
            and self.y <= point.y < self.y + self.height
        )

    def intersects(self, other: "Rect") -> bool:
        """Check whether this rectangle intersects another rectangle.

        Degenerate rectangles of zero (or negative) area never intersect
        anything, which keeps range queries and deletion no-ops for them.
        """
        if (
            self.width <= 0
            or self.height <= 0
            or other.width <= 0
            or other.height <= 0
        ):
            return False
        return not (
            self.x + self.width <= other.x
            or other.x + other.width <= self.x
            or self.y + self.height <= other.y
            or other.y + other.height <= self.y
        )

    def area(self) -> int:
        """Return rectangle area in pixels."""
        return self.width * self.height

    def as_box(self) -> Tuple[int, int, int, int]:
        """Return rectangle as ``(left, top, right, bottom)`` box."""
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    def can_subdivide(self) -> bool:
        """Return True if the rectangle can be split into four quadrants."""
        return self.width > 1 or self.height > 1


@dataclass
class Quadtree:
    """Quadtree node representing a rectangular image region.

    Attributes:
        boundary: Region covered by this node.
        mean_color: Average color of the region.
        error: Color variance/error for the region.
        depth: Depth of this node in the tree (root has depth 0).
        children: Four child nodes in order: NW, NE, SW, SE. Empty for leaves.
        deleted: True if this whole region was deleted and stores no data.
    """

    boundary: Rect
    mean_color: Color
    error: float = 0.0
    depth: int = 0
    children: List["Quadtree"] = field(default_factory=list)
    deleted: bool = False

    @property
    def is_leaf(self) -> bool:
        """Return True if the node has no children."""
        return not self.children

    def insert(self, point: Point, color: Color) -> bool:
        """Insert a point into the tree.

        The node is split along the path to ``point`` until the point maps to a
        single pixel cell. Only that cell receives the new color; neighboring
        cells keep their previous colors. Inserting a point into an occupied
        pixel replaces its color.

        For image compression the tree is typically built in bulk via
        :meth:`build_from_pixels`, but this method is provided to satisfy the
        required tree API and to support incremental usage.

        Args:
            point: Point to insert.
            color: Color associated with the point.

        Returns:
            True if the point was inserted into this node/subtree, False otherwise.
        """
        if not self.boundary.contains(point):
            return False

        # Descend into the child that owns the point, if the node is split.
        if not self.is_leaf:
            for child in self.children:
                if child.insert(point, color):
                    return True
            return False

        # A leaf spanning more than one pixel is split so that the inserted
        # point gets its own cell instead of recoloring the whole region.
        if self.boundary.width > 1 or self.boundary.height > 1:
            # If this region was deleted, its new children stay empty until the
            # inserted point reactivates the branch that owns it.
            self._split_leaf()
            self.deleted = False
            for child in self.children:
                if child.insert(point, color):
                    return True
            return False

        # The point now maps to a single pixel; store the inserted value and
        # reactivate the cell if it was previously deleted.
        self.mean_color = color
        self.error = 0.0
        self.deleted = False
        return True

    def subdivide(
        self,
        pixels: Sequence[Sequence[Color]],
        threshold: float,
        min_size: int,
        max_depth: int,
    ) -> None:
        """Split this node into four children and build them recursively."""
        if self.depth >= max_depth:
            return
        # Compare the larger side with ``min_size``: a 1-pixel-wide (or
        # 1-pixel-tall) strip can still be split along its long axis.
        if max(self.boundary.width, self.boundary.height) <= min_size:
            return
        if not self.boundary.can_subdivide():
            return

        children: List[Quadtree] = []
        for rect in self._quadrant_rects():
            child = Quadtree.build_from_pixels(
                pixels=pixels,
                boundary=rect,
                threshold=threshold,
                min_size=min_size,
                max_depth=max_depth,
                depth=self.depth + 1,
            )
            children.append(child)
        self.children = children

    def _quadrant_rects(self) -> List[Rect]:
        """Return non-empty quadrant rectangles for this node."""
        mid_w = self.boundary.width // 2
        mid_h = self.boundary.height // 2
        # Ensure non-empty quadrants when dimensions are odd.
        widths = (mid_w, self.boundary.width - mid_w)
        heights = (mid_h, self.boundary.height - mid_h)

        rects = [
            Rect(self.boundary.x, self.boundary.y, widths[0], heights[0]),  # NW
            Rect(self.boundary.x + widths[0], self.boundary.y, widths[1], heights[0]),  # NE
            Rect(self.boundary.x, self.boundary.y + heights[0], widths[0], heights[1]),  # SW
            Rect(
                self.boundary.x + widths[0],
                self.boundary.y + heights[0],
                widths[1],
                heights[1],
            ),  # SE
        ]
        return [rect for rect in rects if rect.width > 0 and rect.height > 0]

    def _split_leaf(self) -> None:
        """Split a leaf into four children inheriting its current color.

        Unlike :meth:`subdivide`, this does not need pixel data: each child is
        initialized with the parent's mean color so that only the inserted
        point's cell is eventually recolored.
        """
        self.children = [
            Quadtree(
                boundary=rect,
                mean_color=self.mean_color,
                error=self.error,
                depth=self.depth + 1,
                deleted=self.deleted,
            )
            for rect in self._quadrant_rects()
        ]

    @classmethod
    def build_from_pixels(
        cls,
        pixels: Sequence[Sequence[Color]],
        boundary: Rect,
        threshold: float,
        min_size: int = 1,
        max_depth: int = 32,
        depth: int = 0,
    ) -> "Quadtree":
        """Build a quadtree from pixel data.

        Args:
            pixels: 2D pixel matrix indexed as ``pixels[y][x]``.
            boundary: Region represented by this node.
            threshold: Split threshold based on color error (0-255+ range).
            min_size: Minimum width/height before stopping subdivision.
            max_depth: Maximum tree depth.
            depth: Current depth (used internally).

        Returns:
            Root node of the built quadtree.
        """
        mean_color, error = _region_stats(pixels, boundary)
        node = cls(boundary=boundary, mean_color=mean_color, error=error, depth=depth)

        should_split = (
            error > threshold
            and depth < max_depth
            and max(boundary.width, boundary.height) > min_size
            and boundary.can_subdivide()
        )
        if should_split:
            node.subdivide(
                pixels=pixels,
                threshold=threshold,
                min_size=min_size,
                max_depth=max_depth,
            )
        return node

    def query_range(self, region: Rect) -> List["Quadtree"]:
        """Return leaf nodes whose regions intersect the given range/area.

        Args:
            region: Query rectangle.

        Returns:
            List of matching leaf nodes.
        """
        if self.deleted or region.width <= 0 or region.height <= 0:
            return []
        if not self.boundary.intersects(region):
            return []

        if self.is_leaf:
            return [self]

        matches: List[Quadtree] = []
        for child in self.children:
            matches.extend(child.query_range(region))
        return matches

    def delete(self, region: Rect) -> bool:
        """Delete (prune) all data intersecting a region.

        Affected leaves are split as needed so the deletion is exact down to
        pixel cells. Deleted nodes stay in the tree as empty placeholders, which
        keeps the full region coverage and allows :meth:`insert` to reactivate
        any previously deleted area. A branch whose whole region is empty is
        collapsed into one deleted node.

        Args:
            region: Area to delete/prune.

        Returns:
            True if this node/subtree is now completely deleted, False otherwise.
        """
        if region.width <= 0 or region.height <= 0:
            return False
        if self.deleted:
            return True
        if not self.boundary.intersects(region):
            return False

        # If the whole node is inside the region, delete it.
        if _contains_rect(region, self.boundary):
            self._mark_deleted()
            return True

        if self.is_leaf:
            # A single pixel cannot be split; a partial overlap keeps it.
            if not self.boundary.can_subdivide():
                return False
            # Split the leaf so the requested region can be removed exactly.
            self._split_leaf()

        for child in self.children:
            child.delete(region)

        # Collapse a branch if all of its children are now empty.
        if all(child.deleted for child in self.children):
            self._mark_deleted()
            return True
        return False

    def _mark_deleted(self) -> None:
        """Mark this node as an empty placeholder for its whole region."""
        self.children.clear()
        self.deleted = True
        self.error = 0.0

    def leaves(self) -> Iterator["Quadtree"]:
        """Iterate over non-empty leaf nodes in depth-first order."""
        if self.deleted:
            return
        if self.is_leaf:
            yield self
            return
        for child in self.children:
            yield from child.leaves()

    def count_nodes(self) -> int:
        """Return the total number of non-empty nodes in the tree."""
        if self.deleted:
            return 0
        return 1 + sum(child.count_nodes() for child in self.children)

    def count_leaves(self) -> int:
        """Return the number of non-empty leaf nodes in the tree."""
        if self.deleted:
            return 0
        if self.is_leaf:
            return 1
        return sum(child.count_leaves() for child in self.children)

    def max_depth(self) -> int:
        """Return the maximum depth of the tree, or -1 if it is empty."""
        if self.deleted:
            return -1
        if self.is_leaf:
            return self.depth
        return max(child.max_depth() for child in self.children)


def _contains_rect(outer: Rect, inner: Rect) -> bool:
    """Return True if ``outer`` fully contains ``inner``."""
    return (
        outer.x <= inner.x
        and outer.y <= inner.y
        and outer.x + outer.width >= inner.x + inner.width
        and outer.y + outer.height >= inner.y + inner.height
    )


def _region_stats(
    pixels: Sequence[Sequence[Color]],
    boundary: Rect,
) -> Tuple[Color, float]:
    """Compute average color and color error for a rectangular region.

    The error metric is the mean per-channel absolute deviation from the mean
    color. It is cheap to compute and works well as a split criterion.
    """
    r_total = 0
    g_total = 0
    b_total = 0
    count = boundary.width * boundary.height
    if count <= 0:
        return (0, 0, 0), 0.0

    for y in range(boundary.y, boundary.y + boundary.height):
        row = pixels[y]
        for x in range(boundary.x, boundary.x + boundary.width):
            r, g, b = row[x]
            r_total += int(r)
            g_total += int(g)
            b_total += int(b)

    mean = (r_total // count, g_total // count, b_total // count)

    # Compute mean absolute deviation (per channel, averaged).
    dev_total = 0
    mr, mg, mb = mean
    for y in range(boundary.y, boundary.y + boundary.height):
        row = pixels[y]
        for x in range(boundary.x, boundary.x + boundary.width):
            r, g, b = row[x]
            dev_total += abs(int(r) - mr) + abs(int(g) - mg) + abs(int(b) - mb)

    error = dev_total / (count * 3)
    return mean, error
