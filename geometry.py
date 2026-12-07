"""
geometry.py
Geometry pipeline for converting TAMU_LOGO.png into square, aspect-ratio-preserving
2D material maps (0 = reflector, 1 = fuel) generated independently at each resolution N.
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

DEFAULT_RESOLUTIONS = [64, 128, 256, 512]
DEFAULT_LOGO_FILL_FRACTION = 0.75
DEFAULT_REDNESS_THRESHOLD = 0.12


def load_image_rgb(image_path: Path = LOGO_IMAGE_PATH) -> np.ndarray:
    """Load an image as float32 RGB in [0, 1], compositing transparency onto white."""
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(
            f"Could not find logo image at '{image_path.resolve()}'. "
            "Check LOGO_IMAGE_PATH in config.py."
        )
    with Image.open(image_path) as im:
        rgba = im.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(white_bg, rgba).convert("RGB")
        return np.asarray(composited, dtype=np.float32) / 255.0


def threshold_maroon_fuel(
    rgb: np.ndarray,
    redness_threshold: float = DEFAULT_REDNESS_THRESHOLD,
) -> np.ndarray:
    """
    Classify Texas A&M maroon pixels as fuel (1) and background/white/gray/black as reflector (0).

    TAMU maroon (#500000 -> R=0.314, G=0, B=0) has strong red excess:
        red_excess = R - max(G, B)
    White, gray, and black all have red_excess == 0, so this cleanly isolates
    maroon lettering without picking up dark outlines or neutral backgrounds.
    """
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]
    red_excess = r - np.maximum(g, b)
    mask = (red_excess > redness_threshold) & (r > 0.12)
    return mask.astype(np.uint8)


def embed_in_square_canvas(
    mask_hr: np.ndarray,
    logo_fill_fraction: float = DEFAULT_LOGO_FILL_FRACTION,
) -> tuple[np.ndarray, dict]:
    """
    Crop to the tight bounding box of fuel pixels and center onto a square
    reflector canvas without distorting the logo's aspect ratio.

    `logo_fill_fraction` sets the ratio (longest logo dimension / square side length).
    For example, 0.75 guarantees at least a 12.5% reflector margin on all four sides.
    """
    if not (0.1 <= logo_fill_fraction <= 1.0):
        raise ValueError("logo_fill_fraction must be between 0.1 and 1.0.")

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

    max_dim = max(h_crop, w_crop)
    canvas_size = int(round(max_dim / logo_fill_fraction))
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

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
    Resample high-res square binary mask directly to (resolution, resolution).
    Uses BOX area-averaging when downsampling so each cell's value reflects
    exact fractional fuel coverage, then thresholds at 50% area coverage.
    """
    if resolution < 1:
        raise ValueError(f"resolution must be >= 1, got {resolution}")

    src_size = square_mask.shape[0]
    resample_mode = (
        Image.Resampling.BOX
        if resolution <= src_size
        else Image.Resampling.BILINEAR
    )
    pil_mask = Image.fromarray((square_mask * 255).astype(np.uint8), mode="L")
    resized = pil_mask.resize((resolution, resolution), resample=resample_mode)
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
    Generate a fresh (resolution x resolution) 2D material map directly from
    `image_path` without upsampling from a coarse base grid.
    """
    rgb = load_image_rgb(image_path)
    mask_hr = threshold_maroon_fuel(rgb, redness_threshold=redness_threshold)
    square_hr, meta = embed_in_square_canvas(
        mask_hr, logo_fill_fraction=logo_fill_fraction
    )
    mat_map = resample_binary_mask(square_hr, resolution=resolution)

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
    Return the (resolution x resolution) material map for `resolution`.
    By default (`force_regenerate=True`), regenerates the mesh directly from
    `image_path` at the requested resolution and updates the saved file in data/.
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
    """Plot original logo alongside independently rasterized N x N material maps."""
    cmap = ListedColormap(["#DCE6F2", "#500000"])  # 0 = reflector, 1 = TAMU maroon fuel
    n_panels = 1 + len(generated_maps)
    fig, axes = plt.subplots(
        1, n_panels, figsize=(3.8 * n_panels, 4.3), constrained_layout=True
    )

    first_meta = generated_maps[0][1]
    axes[0].imshow(rgb)
    axes[0].set_title(
        f"Original Image\n({first_meta['orig_width_px']} x {first_meta['orig_height_px']} px)"
    )
    axes[0].axis("off")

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