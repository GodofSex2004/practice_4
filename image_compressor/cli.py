"""Command-line interface for quadtree image compression."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

from PIL import Image, ImageDraw

from .compressor import (
    ImageCompressor,
    ensure_input_not_overwritten,
    image_to_pixels,
)
from .tree import Quadtree, Rect


@dataclass
class _RegionTaskResult:
    """Internal container for compressed region data."""

    region: Rect
    tree: Quadtree


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="image-compressor",
        description="Compress images using a quadtree (image compression variant).",
    )
    parser.add_argument("input", help="Path to the input image")
    parser.add_argument("output", help="Path to save the compressed image")
    parser.add_argument(
        "--threshold",
        type=float,
        default=20.0,
        help=(
            "Compression/detail threshold (>=0). Higher values produce stronger "
            "compression and lower detail. Default: 20"
        ),
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=4,
        help="Minimum block size (pixels) before stopping subdivision. Default: 4",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=10,
        help="Maximum quadtree depth. Default: 10",
    )
    parser.add_argument(
        "--boundaries",
        default=None,
        help="Optional path to save an image with quadtree boundaries drawn",
    )
    parser.add_argument(
        "--gif",
        default=None,
        help="Optional path to save a progressive compression GIF (bonus)",
    )
    parser.add_argument(
        "--gif-scale",
        type=int,
        default=1,
        help="Downscale factor for GIF frames (>=1). Default: 1",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help=(
            "Number of worker threads for compressing separate areas. "
            "1 disables threading. Default: 1"
        ),
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=256,
        help=(
            "Tile size used when --threads > 1. The image is split into tiles "
            "and compressed in parallel. Default: 256"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    output_path = Path(args.output)
    boundaries_path = Path(args.boundaries) if args.boundaries else None
    gif_path = Path(args.gif) if args.gif else None

    if args.threads < 1:
        parser.error("--threads must be >= 1")
    if args.tile_size < 8:
        parser.error("--tile-size must be >= 8")
    if args.gif_scale < 1:
        parser.error("--gif-scale must be >= 1")

    try:
        ensure_input_not_overwritten(
            input_path,
            output_path,
            boundaries_path,
            gif_path,
        )
    except ValueError as exc:
        parser.error(str(exc))

    compressor = ImageCompressor(min_size=args.min_size, max_depth=args.max_depth)

    if args.threads == 1:
        result = compressor.compress_file(
            input_path=input_path,
            output_path=output_path,
            threshold=args.threshold,
            boundaries_path=boundaries_path,
            gif_path=gif_path,
            gif_scale=args.gif_scale,
        )
        _print_result(result.node_count, result.leaf_count, result.tree_depth, output_path)
        if boundaries_path:
            print(f"Boundaries image: {boundaries_path}")
        if gif_path:
            print(f"GIF: {gif_path}")
        return 0

    # Threaded mode: split into tiles, compress each tile independently, stitch.
    image = Image.open(input_path).convert("RGB")
    pixels = image_to_pixels(image)
    regions = _split_into_regions(image.size, tile_size=args.tile_size)
    results = _compress_regions_threaded(
        pixels=pixels,
        regions=regions,
        threshold=args.threshold,
        min_size=args.min_size,
        max_depth=args.max_depth,
        threads=args.threads,
    )

    compressed = Image.new("RGB", image.size)
    draw = ImageDraw.Draw(compressed)
    total_nodes = 0
    total_leaves = 0
    max_tree_depth = 0

    for item in results:
        for leaf in item.tree.leaves():
            draw.rectangle(leaf.boundary.as_box(), fill=leaf.mean_color)
        total_nodes += item.tree.count_nodes()
        total_leaves += item.tree.count_leaves()
        max_tree_depth = max(max_tree_depth, item.tree.max_depth())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    compressed.save(output_path)

    if boundaries_path is not None:
        boundary_image = image.copy()
        bdraw = ImageDraw.Draw(boundary_image)
        for item in results:
            for leaf in item.tree.leaves():
                bdraw.rectangle(leaf.boundary.as_box(), outline=(255, 0, 0), width=1)
        boundaries_path.parent.mkdir(parents=True, exist_ok=True)
        boundary_image.save(boundaries_path)

    if gif_path is not None:
        # Animate the actual per-tile trees used for the output. Building a
        # separate global tree here would show a different compression result.
        frames = compressor.render_progressive_frames_many(
            [item.tree for item in results],
            image.size,
            scale=args.gif_scale,
        )
        if frames:
            gif_path.parent.mkdir(parents=True, exist_ok=True)
            frames[0].save(
                gif_path,
                save_all=True,
                append_images=frames[1:],
                duration=350,
                loop=0,
                optimize=False,
            )

    _print_result(total_nodes, total_leaves, max_tree_depth, output_path)
    if boundaries_path:
        print(f"Boundaries image: {boundaries_path}")
    if gif_path:
        print(f"GIF: {gif_path}")
    print(f"Threads used: {args.threads} (tile size: {args.tile_size})")
    return 0


def _split_into_regions(size: Tuple[int, int], tile_size: int) -> List[Rect]:
    """Split image area into rectangular tiles."""
    width, height = size
    regions: List[Rect] = []
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            regions.append(
                Rect(x=x, y=y, width=min(tile_size, width - x), height=min(tile_size, height - y))
            )
    return regions


def _compress_regions_threaded(
    *,
    pixels: Sequence[Sequence[Tuple[int, int, int]]],
    regions: Sequence[Rect],
    threshold: float,
    min_size: int,
    max_depth: int,
    threads: int,
) -> List[_RegionTaskResult]:
    """Compress regions in parallel using threads."""

    def worker(region: Rect) -> _RegionTaskResult:
        tree = Quadtree.build_from_pixels(
            pixels=pixels,
            boundary=region,
            threshold=threshold,
            min_size=min_size,
            max_depth=max_depth,
            depth=0,
        )
        return _RegionTaskResult(region=region, tree=tree)

    with ThreadPoolExecutor(max_workers=threads) as executor:
        return list(executor.map(worker, regions))


def _print_result(node_count: int, leaf_count: int, tree_depth: int, output_path: Path) -> None:
    """Print a short summary."""
    print("Compression completed.")
    print(f"Output: {output_path}")
    print(f"Quadtree nodes: {node_count}")
    print(f"Quadtree leaves (blocks): {leaf_count}")
    print(f"Quadtree depth: {tree_depth}")


if __name__ == "__main__":
    raise SystemExit(main())
