"""Image compression logic built on top of the quadtree module."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw

from .tree import Color, Quadtree, Rect

Box = Tuple[int, int, int, int]


def ensure_input_not_overwritten(
    source_path: str | Path,
    *output_paths: str | Path | None,
) -> None:
    """Raise ``ValueError`` if any output path points at the source image."""
    source = Path(source_path)
    for output_path in output_paths:
        if output_path is None:
            continue
        output = Path(output_path)
        if _paths_refer_to_same_file(source, output):
            raise ValueError(
                f"Refusing to overwrite the input image: {source} "
                f"(destination: {output})"
            )


def _paths_refer_to_same_file(first: Path, second: Path) -> bool:
    """Return True if two paths resolve to the same filesystem entry."""
    try:
        if first.exists() and second.exists():
            return first.samefile(second)
    except OSError:
        pass
    try:
        return first.resolve() == second.resolve()
    except OSError:
        return False


@dataclass
class CompressionResult:
    """Result of an image compression run."""

    source_path: Path
    output_path: Path
    boundaries_path: Optional[Path]
    gif_path: Optional[Path]
    threshold: float
    min_size: int
    max_depth: int
    node_count: int
    leaf_count: int
    tree_depth: int


class ImageCompressor:
    """Compress images by splitting heterogeneous regions with a quadtree.

    The compressor builds a quadtree over the input image. Each leaf stores the
    average color of its region and is rendered as a filled rectangle, producing
    a blocky compressed approximation of the original image.
    """

    def __init__(self, min_size: int = 4, max_depth: int = 10) -> None:
        if min_size < 1:
            raise ValueError("min_size must be >= 1")
        if max_depth < 0:
            raise ValueError("max_depth must be >= 0")
        self.min_size = min_size
        self.max_depth = max_depth

    def compress_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        threshold: float,
        *,
        boundaries_path: str | Path | None = None,
        gif_path: str | Path | None = None,
        gif_scale: int = 1,
    ) -> CompressionResult:
        """Compress an image file and save outputs.

        Args:
            input_path: Path to source image.
            output_path: Path for compressed image.
            threshold: Detail threshold. Higher value => stronger compression.
            boundaries_path: Optional path to save boundary visualization.
            gif_path: Optional path to save progressive GIF.
            gif_scale: Downscale factor for GIF frames (1 = original size).

        Returns:
            CompressionResult with metadata about the run.
        """
        source = Path(input_path)
        output = Path(output_path)
        boundaries = Path(boundaries_path) if boundaries_path else None
        gif = Path(gif_path) if gif_path else None

        ensure_input_not_overwritten(source, output, boundaries, gif)

        image = Image.open(source).convert("RGB")
        pixels = image_to_pixels(image)
        root = self.build_tree(pixels, threshold=threshold)

        compressed = self.render(root, image.size)
        output.parent.mkdir(parents=True, exist_ok=True)
        compressed.save(output)

        if boundaries is not None:
            boundary_image = self.render_boundaries(root, image.size, base_image=image)
            boundaries.parent.mkdir(parents=True, exist_ok=True)
            boundary_image.save(boundaries)

        if gif is not None:
            frames = self.render_progressive_frames(root, image.size, scale=gif_scale)
            if frames:
                gif.parent.mkdir(parents=True, exist_ok=True)
                duration_ms = 350
                frames[0].save(
                    gif,
                    save_all=True,
                    append_images=frames[1:],
                    duration=duration_ms,
                    loop=0,
                    optimize=False,
                )

        return CompressionResult(
            source_path=source,
            output_path=output,
            boundaries_path=boundaries,
            gif_path=gif,
            threshold=threshold,
            min_size=self.min_size,
            max_depth=self.max_depth,
            node_count=root.count_nodes(),
            leaf_count=root.count_leaves(),
            tree_depth=root.max_depth(),
        )

    def build_tree(self, pixels: Sequence[Sequence[Color]], threshold: float) -> Quadtree:
        """Build a quadtree from a pixel matrix."""
        if threshold < 0:
            raise ValueError("threshold must be >= 0")
        if not pixels or not pixels[0]:
            raise ValueError("pixels must not be empty")

        height = len(pixels)
        width = len(pixels[0])
        boundary = Rect(0, 0, width, height)
        return Quadtree.build_from_pixels(
            pixels=pixels,
            boundary=boundary,
            threshold=threshold,
            min_size=self.min_size,
            max_depth=self.max_depth,
            depth=0,
        )

    def render(self, root: Quadtree, size: Tuple[int, int]) -> Image.Image:
        """Render the compressed image from quadtree leaves."""
        image = Image.new("RGB", size)
        draw = ImageDraw.Draw(image)
        for leaf in root.leaves():
            draw.rectangle(leaf.boundary.as_box(), fill=leaf.mean_color)
        return image

    def render_boundaries(
        self,
        root: Quadtree,
        size: Tuple[int, int],
        *,
        base_image: Optional[Image.Image] = None,
        line_color: Color = (255, 0, 0),
        line_width: int = 1,
    ) -> Image.Image:
        """Render quadtree boundaries over the image or a blank canvas."""
        if base_image is None:
            image = Image.new("RGB", size, (255, 255, 255))
        else:
            image = base_image.convert("RGB").copy()
        draw = ImageDraw.Draw(image)
        for leaf in root.leaves():
            draw.rectangle(leaf.boundary.as_box(), outline=line_color, width=line_width)
        return image

    def render_progressive_frames(
        self,
        root: Quadtree,
        size: Tuple[int, int],
        *,
        scale: int = 1,
        line_color: Color = (255, 0, 0),
    ) -> List[Image.Image]:
        """Render frames showing progressive subdivision of one tree."""
        return self.render_progressive_frames_many(
            [root],
            size,
            scale=scale,
            line_color=line_color,
        )

    def render_progressive_frames_many(
        self,
        roots: Sequence[Quadtree],
        size: Tuple[int, int],
        *,
        scale: int = 1,
        line_color: Color = (255, 0, 0),
    ) -> List[Image.Image]:
        """Render progressive frames for one tree or a forest of tile trees.

        The last frame is rendered exactly like :meth:`render`, so it always
        matches the actual compression result (including threaded tile mode).
        Intermediate frames additionally draw subdivision boundaries.
        """
        if scale < 1:
            raise ValueError("scale must be >= 1")

        active_roots = [root for root in roots if not root.deleted]
        if not active_roots:
            return []

        max_depth = max(root.max_depth() for root in active_roots)
        frames: List[Image.Image] = []
        for depth in range(max_depth + 1):
            frame = self._render_depth_frame_many(
                active_roots,
                size=size,
                depth_limit=depth,
            )
            if depth < max_depth:
                draw = ImageDraw.Draw(frame)
                for root in active_roots:
                    for node in _nodes_at_or_leaves_before_depth(root, depth):
                        draw.rectangle(
                            node.boundary.as_box(),
                            outline=line_color,
                            width=1,
                        )

            if scale > 1:
                frame = frame.resize(
                    (max(1, size[0] // scale), max(1, size[1] // scale)),
                    Image.Resampling.NEAREST,
                )
            frames.append(frame)
        return frames

    def _render_depth_frame(
        self,
        root: Quadtree,
        *,
        size: Tuple[int, int],
        depth_limit: int,
    ) -> Image.Image:
        """Render an image using nodes at ``depth_limit`` (or leaves above it)."""
        return self._render_depth_frame_many(
            [root],
            size=size,
            depth_limit=depth_limit,
        )

    def _render_depth_frame_many(
        self,
        roots: Sequence[Quadtree],
        *,
        size: Tuple[int, int],
        depth_limit: int,
    ) -> Image.Image:
        """Render a depth-limited view over one tree or a forest of trees."""
        image = Image.new("RGB", size)
        draw = ImageDraw.Draw(image)
        for root in roots:
            for node in _nodes_at_or_leaves_before_depth(root, depth_limit):
                draw.rectangle(node.boundary.as_box(), fill=node.mean_color)
        return image

    def compress_region(
        self,
        root: Quadtree,
        region: Rect,
    ) -> List[Quadtree]:
        """Return nodes in a selected range/area (tree range query helper).

        This exposes the required "range/region query" capability of the tree in a
        way that is meaningful for image regions.
        """
        return root.query_range(region)


def image_to_pixels(image: Image.Image) -> List[List[Color]]:
    """Convert PIL image to a 2D list of RGB tuples indexed as [y][x]."""
    width, height = image.size
    raw = list(image.getdata())
    pixels: List[List[Color]] = []
    for y in range(height):
        start = y * width
        row = [tuple(raw[start + x]) for x in range(width)]  # type: ignore[misc]
        pixels.append(row)  # type: ignore[arg-type]
    return pixels


def _nodes_at_or_leaves_before_depth(root: Quadtree, depth_limit: int) -> List[Quadtree]:
    """Collect nodes to render for a progressive frame."""
    result: List[Quadtree] = []

    def walk(node: Quadtree) -> None:
        if node.deleted:
            return
        if node.is_leaf or node.depth == depth_limit:
            result.append(node)
            return
        for child in node.children:
            walk(child)

    walk(root)
    return result
