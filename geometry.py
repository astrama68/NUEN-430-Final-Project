"""
geometry.py
===========
Image-to-mesh geometry pipeline for the 2D Texas A&M "Block T" reactor model.

Converts a high-resolution logo image (`TAMU_LOGO.png`) into square,
aspect-ratio-preserving 2D material ID grids (0 = reflector, 1 = fuel)
generated *independently* at each target mesh resolution N x N.

Pipeline Stages
---------------
1. Load RGB image and composite any alpha transparency onto a white background.
2. Segment Texas A&M maroon pixels as fuel (`FUEL_ID = 1`) via a red-excess
   color filter, leaving white/gray/black regions as reflector (`REFLECTOR_ID = 0`).
3. Crop tightly around the fuel mask and center it inside a square reflector
   canvas so the logo's aspect ratio is preserved with a guaranteed outer
   reflector margin.
4. Resample the high-resolution square binary mask directly to (N, N) using
   exact area-averaging (`Image.Resampling.BOX`) and threshold at >= 50% cell
   fuel coverage, saving the resulting `.npy` grid and `_meta.json` summary.

Generating each resolution directly from the high-resolution source image
(rather than upsampling a coarse grid) ensures boundary staircases sharpen
monotonically with N and prevents coarse-grid quantization artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image

from config import DATA_DIR, FIGURES_DIR, FUEL_ID, LOGO_IMAGE_PATH, REFLECTOR_ID

# Default mesh refinement sequence (dyadic powers of 2 to avoid grid-phase shifts)
DEFAULT_RESOLUTIONS = [64, 128, 256, 512]

# Ratio of the logo's longest dimension to the square domain side length `a`.
# A value of 0.75 guarantees at least a (1 - 0.75) / 2 = 12.5% reflector margin
# on every side of the core.
DEFAULT_LOGO_FILL_FRACTION = 0.75

# Minimum red channel excess R - max(G, B) required to classify a pixel as maroon fuel
DEFAULT_REDNESS_THRESHOLD = 0.12


def load_image_rgb(image_path: Path = LOGO_IMAGE_PATH) -> np.ndarray:
    """
    Load an image as a normalized float32 RGB array in [0.0, 1.0].

    Any transparent (alpha < 255) pixels are composited onto a solid white
    background so transparent margins are treated as background reflector rather
    than black.

    Args:
        image_path: Path to the source logo image file.

    Returns:
        np.ndarray: Array of shape (H, W, 3) with dtype float32 in [0.0, 1.0].

    Raises:
        FileNotFoundError: If `image_path` does not exist on disk.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(
            f"Could not find logo image at '{image_path.resolve()}'. "
            "Check LOGO_IMAGE_PATH in config.py."
        )

    with Image.open(image_path) as im:
        # Convert to RGBA first so PNG alpha channels are handled uniformly
        rgba = im.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        # Composite onto white, drop the alpha channel, and scale 8-bit ints to [0, 1]
        composited = Image.alpha_composite(white_bg, rgba).convert("RGB")
        return np.asarray(composited, dtype=np.float32) / 255.0


def threshold_maroon_fuel(
    rgb: np.ndarray,
    redness_threshold: float = DEFAULT_REDNESS_THRESHOLD,
) -> np.ndarray:
    """
    Classify Texas A&M maroon pixels as fuel (1) and background pixels as reflector (0).

    Texas A&M maroon (#500000 -> R = 0.314, G = 0.0, B = 0.0) exhibits a strong
    red excess relative to green and blue:
        red_excess = R - max(G, B)
    Neutral colors (white, gray, and black) satisfy R == G == B (red_excess == 0),
    allowing clean segmentation of the maroon lettering without capturing dark
    borders or anti-aliased neutral shading.

    Args:
        rgb: Normalized RGB image array of shape (H, W, 3) in [0.0, 1.0].
        redness_threshold: Minimum red-excess value to classify a pixel as fuel.

    Returns:
        np.ndarray: Binary uint8 mask of shape (H, W) with values in {0, 1}.
    """
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    # Compute per-pixel red dominance over both green and blue channels
    red_excess = r - np.maximum(g, b)

    # Require both sufficient red excess and minimum red brightness (r > 0.12)
    mask = (red_excess > redness_threshold) & (r > 0.12)
    return mask.astype(np.uint8)


def embed_in_square_canvas(
    mask_hr: np.ndarray,
    logo_fill_fraction: float = DEFAULT_LOGO_FILL_FRACTION,
) -> tuple[np.ndarray, dict]:
    """
    Crop to the tight fuel bounding box and center inside a square reflector canvas.

    Preserves the logo's native aspect ratio while ensuring uniform padding
    around the core so the physical reactor domain is a square [0, a] x [0, a].

    Args:
        mask_hr: High-resolution binary fuel mask of shape (H, W) in {0, 1}.
        logo_fill_fraction: Fraction of the square side length spanned by the
            logo's longest axis (must be in [0.1, 1.0]).

    Returns:
        tuple[np.ndarray, dict]:
            - canvas: Square uint8 binary mask of shape (canvas_size, canvas_size).
            - meta: Dictionary recording pixel dimensions, fill fractions, and
              logo aspect ratio.

    Raises:
        ValueError: If `logo_fill_fraction` is outside [0.1, 1.0] or if no fuel
            pixels are present in `mask_hr`.
    """
    if not (0.1 <= logo_fill_fraction <= 1.0):
        raise ValueError("logo_fill_fraction must be between 0.1 and 1.0.")

    # Locate all active fuel pixel coordinates to form a tight bounding box
    ys, xs = np.where(mask_hr > 0)
    if ys.size == 0:
        raise ValueError(
            "No maroon fuel pixels were detected. Try lowering --threshold "
            "or inspect the image RGB values."
        )

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = mask_hr[y0:y1, x0:x1]
    h_crop, w_crop = cropped.shape

    # Size the square canvas from the longest cropped axis to preserve aspect ratio
    max_dim = max(h_crop, w_crop)
    canvas_size = int(round(max_dim / logo_fill_fraction))
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    # Center the cropped logo inside the reflector canvas
    y_off = (canvas_size - h_crop) // 2
    x_off = (canvas_size - w_crop) // 2
    canvas[y_off : y_off + h_crop, x_off : x_off + w_crop] = cropped

    meta = {
        "orig_height_px": int(mask_hr.shape[0]),
        "orig_width_px": int(mask_hr.shape[1]),
        "crop_height_px": int(h_crop),
        "crop_width_px": int(w_crop),
        "canvas_size_px": int(canvas_size),
        "logo_fill_fraction": float(logo_fill_fraction),
        "logo_width_fraction": float(w_crop / canvas_size),
        "logo_height_fraction": float(h_crop / canvas_size),
        "logo_aspect_ratio_w_over_h": float(w_crop / h_crop),
    }
    return canvas, meta


def resample_binary_mask(square_mask: np.ndarray, resolution: int) -> np.ndarray:
    """
    Resample the high-resolution square binary mask onto an (N, N) finite-volume grid.

    When downsampling (`resolution <= src_size`), `Image.Resampling.BOX` computes
    exact area-averaged pixel intensities over each target cell footprint, so the
    normalized grayscale value in [0, 1] equals the true fractional fuel area in
    that cell. Cells with >= 50% fuel coverage are assigned `FUEL_ID`.

    Args:
        square_mask: High-resolution square binary mask in {0, 1}.
        resolution: Target grid dimension N (producing an N x N material map).

    Returns:
        np.ndarray: 2D material ID array of shape (N, N) with dtype int8
            containing `REFLECTOR_ID` (0) and `FUEL_ID` (1).

    Raises:
        ValueError: If `resolution < 1`.
    """
    if resolution < 1:
        raise ValueError(f"resolution must be >= 1, got {resolution}")

    src_size = square_mask.shape[0]
    # Use exact BOX area-averaging for downsampling; fall back to BILINEAR if N > src_size
    resample_mode = (
        Image.Resampling.BOX
        if resolution <= src_size
        else Image.Resampling.BILINEAR
    )

    # Scale binary {0, 1} mask to 8-bit {0, 255} grayscale for Pillow resampling
    pil_mask = Image.fromarray((square_mask * 255).astype(np.uint8), mode="L")
    resized = pil_mask.resize((resolution, resolution), resample=resample_mode)

    # Convert back to fractional fuel area [0.0, 1.0] and apply 50% majority threshold
    frac = np.asarray(resized, dtype=np.float32) / 255.0
    return np.where(frac >= 0.5, FUEL_ID, REFLECTOR_ID).astype(np.int8)


def generate_logo_material_map(
    resolution: int,
    image_path: Path = LOGO_IMAGE_PATH,
    logo_fill_fraction: float = DEFAULT_LOGO_FILL_FRACTION,
    redness_threshold: float = DEFAULT_REDNESS_THRESHOLD,
    save_to_disk: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Generate a fresh (N x N) 2D material map directly from `image_path`.

    Runs the complete segmentation, square embedding, and area-averaged
    resampling workflow independently for `resolution` and optionally persists
    the `.npy` array and `_meta.json` diagnostics to `DATA_DIR`.

    Args:
        resolution: Target grid dimension N.
        image_path: Path to source logo image.
        logo_fill_fraction: Ratio of logo span to square domain side length.
        redness_threshold: Maroon red-excess color threshold.
        save_to_disk: If True, save `tamu_logo_{N}.npy` and metadata JSON to `DATA_DIR`.

    Returns:
        tuple[np.ndarray, dict]: (mat_map, meta) containing the (N, N) int8
            material ID array and full geometric metadata dictionary.
    """
    rgb = load_image_rgb(image_path)
    mask_hr = threshold_maroon_fuel(rgb, redness_threshold=redness_threshold)
    square_hr, meta = embed_in_square_canvas(
        mask_hr, logo_fill_fraction=logo_fill_fraction
    )
    mat_map = resample_binary_mask(square_hr, resolution=resolution)

    # Record discretized fuel inventory and area fraction for mass-quantization tracking
    meta["resolution"] = int(resolution)
    meta["redness_threshold"] = float(redness_threshold)
    meta["fuel_cells"] = int(np.sum(mat_map == FUEL_ID))
    meta["total_cells"] = int(mat_map.size)
    meta["fuel_area_fraction"] = float(np.mean(mat_map == FUEL_ID))
    meta["source_image"] = str(image_path)

    if save_to_disk:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        map_path = DATA_DIR / f"tamu_logo_{resolution}.npy"
        meta_path = DATA_DIR / f"tamu_logo_{resolution}_meta.json"
        np.save(map_path, mat_map)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return mat_map, meta


def load_logo_material_map(
    resolution: int,
    image_path: Path = LOGO_IMAGE_PATH,
    logo_fill_fraction: float = DEFAULT_LOGO_FILL_FRACTION,
    redness_threshold: float = DEFAULT_REDNESS_THRESHOLD,
    force_regenerate: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Load or regenerate the (N x N) material map for `resolution`.

    By default (`force_regenerate=True`), rebuilds the grid directly from
    `image_path` so changes to thresholds or fill fractions take effect
    immediately. Set `force_regenerate=False` to reuse cached `.npy` files.

    Args:
        resolution: Target grid dimension N.
        image_path: Path to source logo image.
        logo_fill_fraction: Ratio of logo span to square domain side length.
        redness_threshold: Maroon red-excess color threshold.
        force_regenerate: If False and cached files exist, load from disk.

    Returns:
        tuple[np.ndarray, dict]: (mat_map, meta) array and metadata dictionary.
    """
    map_path = DATA_DIR / f"tamu_logo_{resolution}.npy"
    meta_path = DATA_DIR / f"tamu_logo_{resolution}_meta.json"

    if not force_regenerate and map_path.exists() and meta_path.exists():
        mat_map = np.load(map_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return mat_map, meta

    return generate_logo_material_map(
        resolution=resolution,
        image_path=image_path,
        logo_fill_fraction=logo_fill_fraction,
        redness_threshold=redness_threshold,
        save_to_disk=True,
    )


def plot_geometry_check(
    rgb: np.ndarray,
    generated_maps: list[tuple[np.ndarray, dict]],
    save_path: Path | None = None,
    show: bool = False,
) -> None:
    """
    Create a multi-panel figure comparing the original RGB logo against each
    independently rasterized N x N material map.

    Args:
        rgb: Original normalized RGB image array of shape (H, W, 3).
        generated_maps: List of (mat_map, meta) tuples across resolutions.
        save_path: Optional output file path for saving the PNG figure.
        show: If True, open an interactive Matplotlib window.
    """
    # Two-color discrete map: light blue-gray (0 = reflector), TAMU maroon (1 = fuel)
    cmap = ListedColormap(["#DCE6F2", "#500000"])
    n_panels = 1 + len(generated_maps)
    fig, axes = plt.subplots(
        1, n_panels, figsize=(3.8 * n_panels, 4.3), constrained_layout=True
    )

    # Panel 0: Original source image
    first_meta = generated_maps[0][1]
    axes[0].imshow(rgb)
    axes[0].set_title(
        f"Original Image\n({first_meta['orig_width_px']} x {first_meta['orig_height_px']} px)"
    )
    axes[0].axis("off")

    # Panels 1..K: Discretized material maps at each resolution N
    for idx, (mat_map, meta) in enumerate(generated_maps, start=1):
        N = mat_map.shape[0]
        ax = axes[idx]
        ax.imshow(mat_map, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(
            f"Rasterized {N}x{N}\n"
            f"Fuel: {meta['fuel_cells']}/{meta['total_cells']} "
            f"({meta['fuel_area_fraction']*100:.2f}%)"
        )
        ax.set_xticks([])
        ax.set_yticks([])

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    """CLI entry point to generate, save, and visually verify N x N material maps."""
    parser = argparse.ArgumentParser(
        description="Build and inspect independent N x N 2D material maps from TAMU_LOGO.png."
    )
    parser.add_argument(
        "--resolutions",
        type=int,
        nargs="+",
        default=DEFAULT_RESOLUTIONS,
        help="Grid resolutions N for independent N x N maps (default: 64 128 256 512).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=LOGO_IMAGE_PATH,
        help=f"Path to source logo image (default: {LOGO_IMAGE_PATH}).",
    )
    parser.add_argument(
        "--fill",
        type=float,
        default=DEFAULT_LOGO_FILL_FRACTION,
        help=f"Fraction of square side length spanned by logo's longest axis (default: {DEFAULT_LOGO_FILL_FRACTION}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_REDNESS_THRESHOLD,
        help=f"Maroon red-excess threshold R - max(G, B) (default: {DEFAULT_REDNESS_THRESHOLD}).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the geometry check window interactively.",
    )
    args = parser.parse_args()

    resolutions = sorted(set(args.resolutions))
    rgb = load_image_rgb(args.image)
    generated_maps: list[tuple[np.ndarray, dict]] = []

    print("Generating independent logo material maps:")
    print("-" * 78)
    print(f"{'Mesh':>9} | {'Fuel Cells':>12} | {'Total Cells':>11} | {'Fuel Area %':>11} | {'Saved File'}")
    print("-" * 78)

    # Generate and log each mesh resolution independently
    for N in resolutions:
        mat_map, meta = generate_logo_material_map(
            resolution=N,
            image_path=args.image,
            logo_fill_fraction=args.fill,
            redness_threshold=args.threshold,
            save_to_disk=True,
        )
        generated_maps.append((mat_map, meta))
        out_file = DATA_DIR / f"tamu_logo_{N}.npy"
        print(
            f"{N:4d}x{N:<4d} | {meta['fuel_cells']:12d} | {meta['total_cells']:11d} | "
            f"{meta['fuel_area_fraction']*100:10.3f}% | {out_file}"
        )

    print("-" * 78)
    preview_path = FIGURES_DIR / "fig0_geometry_check.png"
    plot_geometry_check(
        rgb=rgb,
        generated_maps=generated_maps,
        save_path=preview_path,
        show=args.show,
    )
    print(f"Saved multi-resolution geometry preview to: {preview_path}")


if __name__ == "__main__":
    main()