"""Gate symmetry detection and gap measurement pipeline.

This script implements a classical computer vision approach for distinguishing
between open and closed ticket gates. The method does not rely on supervised
learning; instead, it searches for bilateral symmetry axes and measures the
distance between the inner edges ("wings") on each side of the detected axis.

For every processed image we can persist intermediate visualisations to inspect
the transformation sequence: original frame, contrast
enhancement, edge map, symmetry score profile, axis overlays, and samples of the
measured gap points.

Usage (from the project root)::

    python geometry_gap.py --data-root . --output-root geometry_outputs

Optionally limit the number of analysed images (per class) for a quick dry run::

    python geometry_gap.py --limit 10

Outputs are placed under ``geometry_outputs/<label>/<stem>/`` and a JSON summary
(``geometry_outputs/summary.json``) aggregates the numeric metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class AxisMeasurement:
    axis: int
    symmetry_score: float
    coverage: float
    gap_pixels: Optional[float]
    lane_width_pixels: Optional[float]
    gap_ratio: Optional[float]
    left_median_pixels: Optional[float]
    right_median_pixels: Optional[float]


@dataclass
class WingComponent:
    label: int
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    area: int


@dataclass
class WingPairMeasurement:
    left_label: int
    right_label: int
    axis: int
    gap_pixels: Optional[float]
    lane_width_pixels: Optional[float]
    gap_ratio: Optional[float]
    area_ratio: float
    height_overlap_ratio: float


@dataclass
class AnalysisResult:
    image_path: str
    label_true: Optional[str]
    decision: str
    reason: str
    selected_axis: Optional[int]
    selected_measurement: Optional[AxisMeasurement]
    selected_pair: Optional[WingPairMeasurement]
    symmetry_profile: List[float]
    candidate_axes: List[AxisMeasurement]
    component_pairs: List[WingPairMeasurement]


# ---------------------------------------------------------------------------
# Image processing helpers
# ---------------------------------------------------------------------------


def preprocess_image(image: np.ndarray) -> Dict[str, np.ndarray]:
    """Apply contrast enhancement and edge extraction.

    Returns a dictionary with intermediate representations to ease debugging.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(clahe, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    thick = cv2.dilate(closed, np.ones((3, 5), np.uint8), iterations=1)
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 21))
    wing_mask = cv2.morphologyEx(thick, cv2.MORPH_CLOSE, vertical_kernel)

    return {
        "gray": gray,
        "clahe": clahe,
        "blurred": blurred,
        "edges": edges,
        "closed": closed,
        "wing_mask": wing_mask,
    }


def compute_symmetry_profile(
    edge_image: np.ndarray,
    min_margin: int = 20,
    max_half_width: int = 160,
) -> np.ndarray:
    """Return a per-column symmetry score based on mirrored edge correlation."""

    edge_image = np.asarray(edge_image, dtype=np.float64)
    if edge_image.ndim != 2 or not np.isfinite(edge_image).all():
        raise ValueError('Expected a finite 2D edge image.')
    height, width = edge_image.shape
    scores = np.zeros(width, dtype=np.float32)

    for axis in range(min_margin, width - min_margin):
        half_width = min(axis, width - axis - 1, max_half_width)
        if half_width <= 0:
            continue

        left = edge_image[:, axis - half_width : axis]
        right = edge_image[:, axis + 1 : axis + 1 + half_width]
        if left.size == 0 or right.size == 0:
            continue

        right_flipped = np.flip(right, axis=1)
        numerator = float(np.sum(left * right_flipped))
        denom = float(np.sqrt(np.sum(left**2) * np.sum(right_flipped**2)) + 1e-6)
        scores[axis] = numerator / denom

    # Normalise for easier interpretation (0..1)
    if scores.max() > 0:
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-6)

    return scores


def find_candidate_axes(
    scores: np.ndarray,
    threshold: float = 0.3,
    min_distance: int = 40,
    top_k: int = 3,
) -> List[int]:
    """Pick the top symmetry axes using non-maximum suppression."""

    candidates: List[int] = []
    order = np.argsort(scores)[::-1]
    for axis in order:
        if scores[axis] < threshold:
            break
        if all(abs(axis - chosen) >= min_distance for chosen in candidates):
            candidates.append(int(axis))
        if len(candidates) >= top_k:
            break
    return candidates


def measure_gap(
    edge_image: np.ndarray,
    axis: int,
    row_step: int = 2,
    max_search: int = 150,
    min_edge_value: int = 10,
) -> Tuple[AxisMeasurement, List[Tuple[int, int, int]]]:
    """Estimate the gate gap around a symmetry axis.

    Returns the measurement alongside sampled points (row, left_x, right_x)
    used for later visualisation.
    """

    height, width = edge_image.shape
    rows = range(0, height, row_step)

    gap_samples: List[float] = []
    width_samples: List[float] = []
    left_samples: List[float] = []
    right_samples: List[float] = []
    sample_points: List[Tuple[int, int, int]] = []

    for row in rows:
        row_data = edge_image[row]

        left_idx = None
        for offset in range(1, max_search + 1):
            x = axis - offset
            if x < 0:
                break
            if row_data[x] >= min_edge_value:
                left_idx = x
                break

        right_idx = None
        for offset in range(1, max_search + 1):
            x = axis + offset
            if x >= width:
                break
            if row_data[x] >= min_edge_value:
                right_idx = x
                break

        if left_idx is None or right_idx is None:
            continue

        left_dist = axis - left_idx
        right_dist = right_idx - axis
        if left_dist <= 0 or right_dist <= 0:
            continue

        gap = right_idx - left_idx - 1
        total_width = left_dist + right_dist

        gap_samples.append(float(gap))
        width_samples.append(float(total_width))
        left_samples.append(float(left_dist))
        right_samples.append(float(right_dist))
        sample_points.append((row, left_idx, right_idx))

    total_rows = max(len(rows), 1)
    coverage = len(gap_samples) / total_rows

    if gap_samples and width_samples:
        gap_pixels = float(np.median(gap_samples))
        lane_width = float(np.median(width_samples))
        gap_ratio = float(gap_pixels / (lane_width + 1e-6))
    else:
        gap_pixels = None
        lane_width = None
        gap_ratio = None

    left_median = float(np.median(left_samples)) if left_samples else None
    right_median = float(np.median(right_samples)) if right_samples else None

    measurement = AxisMeasurement(
        axis=axis,
        symmetry_score=0.0,  # overwritten by caller with the actual score
        coverage=float(coverage),
        gap_pixels=gap_pixels,
        lane_width_pixels=lane_width,
        gap_ratio=gap_ratio,
        left_median_pixels=left_median,
        right_median_pixels=right_median,
    )

    return measurement, sample_points


def decide_state(
    measurement: AxisMeasurement,
    coverage_threshold: float = 0.25,
    closed_ratio_threshold: float = 0.18,
    open_ratio_threshold: float = 0.35,
) -> Tuple[str, str]:
    """Return the predicted state and a textual justification."""

    if measurement.coverage < coverage_threshold:
        return "open", "insufficient symmetric edges near the axis"

    if measurement.gap_ratio is None:
        return "open", "gap could not be measured"

    if measurement.gap_ratio < closed_ratio_threshold:
        return "closed", f"gap_ratio={measurement.gap_ratio:.2f} < {closed_ratio_threshold}"

    if measurement.gap_ratio > open_ratio_threshold:
        return "open", f"gap_ratio={measurement.gap_ratio:.2f} > {open_ratio_threshold}"

    return "ambiguous", f"gap_ratio={measurement.gap_ratio:.2f} within hysteresis band"


# ---------------------------------------------------------------------------
# Component-based symmetry pairing
# ---------------------------------------------------------------------------


def extract_components(
    binary_mask: np.ndarray,
    min_area: int = 200,
    min_height_ratio: float = 0.15,
    max_height_ratio: float = 0.95,
) -> Tuple[List[WingComponent], np.ndarray]:
    mask = (binary_mask > 0).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    components: List[WingComponent] = []
    height = mask.shape[0]

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area < min_area:
            continue
        cx, cy = centroids[label]
        if cy < min_height_ratio * height or cy > max_height_ratio * height:
            continue
        components.append(
            WingComponent(
                label=label,
                bbox=(int(x), int(y), int(w), int(h)),
                centroid=(float(cx), float(cy)),
                area=int(area),
            )
        )

    components.sort(key=lambda comp: comp.centroid[0])
    return components, labels


def compute_pair_measurements(
    components: Sequence[WingComponent],
    labels: np.ndarray,
) -> List[WingPairMeasurement]:
    if len(components) < 2:
        return []

    pairs: List[WingPairMeasurement] = []
    column_cache: Dict[int, np.ndarray] = {}

    def component_columns(label: int) -> np.ndarray:
        if label not in column_cache:
            column_cache[label] = np.where(np.any(labels == label, axis=0))[0]
        return column_cache[label]

    for i, left in enumerate(components):
        left_cols = component_columns(left.label)
        if left_cols.size == 0:
            continue
        left_inner = int(left_cols.max())

        for j in range(i + 1, len(components)):
            right = components[j]
            right_cols = component_columns(right.label)
            if right_cols.size == 0:
                continue
            right_inner = int(right_cols.min())
            if right_inner <= left_inner:
                continue

            gap_pixels = float(max(0, right_inner - left_inner - 1))
            lane_width_pixels = float(
                (right.bbox[0] + right.bbox[2]) - left.bbox[0]
            )
            gap_ratio = (
                gap_pixels / (lane_width_pixels + 1e-6)
                if lane_width_pixels > 0
                else None
            )

            area_ratio = min(left.area, right.area) / (max(left.area, right.area) + 1e-6)

            left_top, left_height = left.bbox[1], left.bbox[3]
            right_top, right_height = right.bbox[1], right.bbox[3]
            top = max(left_top, right_top)
            bottom = min(left_top + left_height, right_top + right_height)
            overlap = max(0, bottom - top)
            min_height = max(1e-6, min(left_height, right_height))
            height_overlap = overlap / min_height

            axis = int(round((left_inner + right_inner) / 2))

            pairs.append(
                WingPairMeasurement(
                    left_label=left.label,
                    right_label=right.label,
                    axis=axis,
                    gap_pixels=gap_pixels,
                    lane_width_pixels=lane_width_pixels,
                    gap_ratio=gap_ratio,
                    area_ratio=float(area_ratio),
                    height_overlap_ratio=float(height_overlap),
                )
            )

    return pairs


def select_pair(
    pairs: Sequence[WingPairMeasurement],
    reference_axis: Optional[int],
) -> Optional[WingPairMeasurement]:
    if not pairs:
        return None

    if reference_axis is not None:
        sorted_by_axis = sorted(
            pairs,
            key=lambda p: (abs(p.axis - reference_axis), -p.area_ratio),
        )
        best = sorted_by_axis[0]
        if abs(best.axis - reference_axis) <= 40:
            return best

    return max(
        pairs,
        key=lambda p: (p.area_ratio * p.height_overlap_ratio, -(p.gap_ratio or 0.0)),
    )


def decide_from_pair(
    pair: WingPairMeasurement,
    area_ratio_threshold: float = 0.35,
    height_overlap_threshold: float = 0.4,
    closed_threshold: float = 0.15,
    open_threshold: float = 0.45,
) -> Tuple[str, str]:
    if pair.area_ratio < area_ratio_threshold:
        return "open", f"area ratio {pair.area_ratio:.2f} below {area_ratio_threshold}"
    if pair.height_overlap_ratio < height_overlap_threshold:
        return "open", f"height overlap {pair.height_overlap_ratio:.2f} below {height_overlap_threshold}"
    if pair.gap_ratio is None:
        return "open", "unable to estimate gap between paired wings"
    if pair.gap_ratio < closed_threshold:
        return "closed", f"gap_ratio={pair.gap_ratio:.2f} < {closed_threshold}"
    if pair.gap_ratio > open_threshold:
        return "open", f"gap_ratio={pair.gap_ratio:.2f} > {open_threshold}"
    return "ambiguous", f"gap_ratio={pair.gap_ratio:.2f} within hysteresis band"


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def save_plot_symmetry(
    path: Path, scores: np.ndarray, axes: Sequence[int], selected_axis: Optional[int]
) -> None:
    plt.figure(figsize=(8, 3))
    plt.plot(scores, label="symmetry score")
    for axis in axes:
        plt.axvline(axis, color="orange", linestyle="--", alpha=0.6)
    if selected_axis is not None:
        plt.axvline(selected_axis, color="red", linestyle="-", alpha=0.8, label="selected axis")
    plt.ylim(0, 1)
    plt.xlabel("Image column")
    plt.ylabel("Normalised score")
    plt.title("Bilateral symmetry profile")
    plt.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def draw_axes(image: np.ndarray, axes: Sequence[int], selected_axis: Optional[int]) -> np.ndarray:
    annotated = image.copy()
    height = annotated.shape[0]
    for axis in axes:
        color = (0, 165, 255)  # orange
        cv2.line(annotated, (axis, 0), (axis, height - 1), color, 1, cv2.LINE_AA)
    if selected_axis is not None:
        cv2.line(annotated, (selected_axis, 0), (selected_axis, height - 1), (0, 0, 255), 2, cv2.LINE_AA)
    return annotated


def draw_gap_points(image: np.ndarray, axis: int, sample_points: Sequence[Tuple[int, int, int]]) -> np.ndarray:
    annotated = image.copy()
    for row, left_x, right_x in sample_points:
        cv2.circle(annotated, (left_x, row), 2, (0, 255, 0), -1)
        cv2.circle(annotated, (right_x, row), 2, (0, 255, 0), -1)
    cv2.line(annotated, (axis, 0), (axis, annotated.shape[0] - 1), (0, 0, 255), 1, cv2.LINE_AA)
    return annotated


def draw_components(
    image: np.ndarray,
    components: Sequence[WingComponent],
    selected_pair: Optional[WingPairMeasurement],
) -> np.ndarray:
    annotated = image.copy()
    highlighted_labels = set()
    if selected_pair is not None:
        highlighted_labels = {selected_pair.left_label, selected_pair.right_label}

    for comp in components:
        color = (255, 255, 0)
        thickness = 1
        if comp.label in highlighted_labels:
            color = (0, 255, 255)
            thickness = 2
        x, y, w, h = comp.bbox
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)
        cv2.circle(annotated, (int(comp.centroid[0]), int(comp.centroid[1])), 3, color, -1)

    if selected_pair is not None:
        cv2.line(
            annotated,
            (selected_pair.axis, 0),
            (selected_pair.axis, annotated.shape[0] - 1),
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return annotated


# ---------------------------------------------------------------------------
# Main analysis function
# ---------------------------------------------------------------------------


def analyse_image(image_path: Path, output_dir: Path, label_true: Optional[str], save_visuals: bool = True, max_side: Optional[int] = None) -> AnalysisResult:
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")

    if max_side is not None:
        if max_side < 64:
            raise ValueError('max_side must be at least 64 pixels.')
        height, width = image_bgr.shape[:2]
        scale = min(1.0, max_side / max(height, width))
        if scale < 1:
            image_bgr = cv2.resize(image_bgr, (max(1, round(width*scale)), max(1, round(height*scale))), interpolation=cv2.INTER_AREA)

    intermediates = preprocess_image(image_bgr)
    scores = compute_symmetry_profile(intermediates["closed"])
    candidate_axes = find_candidate_axes(scores)

    axis_measurements: List[AxisMeasurement] = []
    axis_samples: Dict[int, List[Tuple[int, int, int]]] = {}

    for axis in candidate_axes:
        measurement, samples = measure_gap(intermediates["closed"], axis)
        measurement.symmetry_score = float(scores[axis])
        axis_measurements.append(measurement)
        axis_samples[axis] = samples

    # Pick the axis with the best coverage, fall back to the highest symmetry score
    selected_measurement: Optional[AxisMeasurement] = None
    if axis_measurements:
        axis_measurements.sort(key=lambda m: (m.coverage, m.symmetry_score), reverse=True)
        selected_measurement = axis_measurements[0]

    axis_decision: Optional[str] = None
    axis_reason: Optional[str] = None
    if selected_measurement is not None:
        axis_decision, axis_reason = decide_state(selected_measurement)
        selected_axis = selected_measurement.axis
        samples = axis_samples.get(selected_axis, [])
    else:
        selected_axis = None
        samples = []

    # Component pairing ------------------------------------------------------
    component_mask = intermediates["wing_mask"].copy()
    height, width = component_mask.shape
    provisional_axis = selected_axis if selected_axis is not None else (
        candidate_axes[0] if candidate_axes else None
    )
    if provisional_axis is not None:
        strip_half = max(3, int(0.02 * width))
        left = max(0, provisional_axis - strip_half)
        right = min(width, provisional_axis + strip_half)
        component_mask[:, left:right] = 0

    components, labels = extract_components(component_mask)
    pair_measurements = compute_pair_measurements(components, labels)
    reference_axis = provisional_axis
    selected_pair = select_pair(pair_measurements, reference_axis)

    if selected_pair is not None:
        pair_decision, pair_reason = decide_from_pair(selected_pair)
        decision = pair_decision
        reason_parts = [f"pair-based: {pair_reason}"]
        if axis_decision is not None:
            reason_parts.append(f"axis-based: {axis_decision} ({axis_reason})")
        reason = "; ".join(reason_parts)
    elif axis_decision is not None:
        decision = axis_decision
        reason = f"axis-based: {axis_reason}"
    else:
        decision = "ambiguous"
        reason = "no reliable symmetry pair or axis detected"

    # Persist transformations -------------------------------------------------
    if save_visuals:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_image(output_dir / "original.jpg", image_bgr)
        save_image(output_dir / "gray.jpg", intermediates["gray"])
        save_image(output_dir / "clahe.jpg", intermediates["clahe"])
        save_image(output_dir / "edges.jpg", intermediates["edges"])
        save_image(output_dir / "closed_edges.jpg", intermediates["closed"])
        save_image(output_dir / "wing_mask.jpg", intermediates["wing_mask"])
        save_image(output_dir / "component_mask.jpg", component_mask)
        save_plot_symmetry(output_dir / "symmetry_profile.png", scores, candidate_axes, selected_axis)
        axes_overlay = draw_axes(image_bgr, candidate_axes, selected_axis)
        save_image(output_dir / "axes_overlay.jpg", axes_overlay)
        if selected_axis is not None and samples:
            gaps_overlay = draw_gap_points(image_bgr, selected_axis, samples)
            save_image(output_dir / "gap_samples.jpg", gaps_overlay)
        components_overlay = draw_components(image_bgr, components, selected_pair)
        save_image(output_dir / "components_overlay.jpg", components_overlay)

    result = AnalysisResult(
        image_path=str(image_path),
        label_true=label_true,
        decision=decision,
        reason=reason,
        selected_axis=selected_axis,
        selected_measurement=selected_measurement,
        selected_pair=selected_pair,
        symmetry_profile=scores.tolist(),
        candidate_axes=axis_measurements,
        component_pairs=pair_measurements,
    )

    return result


# ---------------------------------------------------------------------------
# Dataset orchestration
# ---------------------------------------------------------------------------


def iter_image_paths(root: Path, limit: Optional[int] = None) -> Iterable[Tuple[Path, Optional[str]]]:
    folders = [root / "open", root / "closed"]
    for folder in folders:
        if not folder.exists():
            continue
        images = sorted(folder.glob("*.jpg"))
        if limit is not None:
            images = images[:limit]
        for path in images:
            yield path, folder.name


def run_dataset(
    data_root: Path,
    output_root: Path,
    limit: Optional[int] = None,
) -> List[AnalysisResult]:
    results: List[AnalysisResult] = []
    for image_path, label in iter_image_paths(data_root, limit=limit):
        relative_dir = Path(label) / image_path.stem
        result = analyse_image(image_path, output_root / relative_dir, label)
        results.append(result)
        print(
            f"Processed {image_path.name}: decision={result.decision} reason={result.reason}"
        )
    return results


def serialise_results(results: Sequence[AnalysisResult], destination: Path) -> None:
    payload = []
    for res in results:
        data = {
            "image_path": res.image_path,
            "label_true": res.label_true,
            "decision": res.decision,
            "reason": res.reason,
            "selected_axis": res.selected_axis,
            "symmetry_profile": res.symmetry_profile,
        }
        if res.selected_measurement is not None:
            data["selected_measurement"] = asdict(res.selected_measurement)
        if res.selected_pair is not None:
            data["selected_pair"] = asdict(res.selected_pair)
        data["candidate_axes"] = [asdict(m) for m in res.candidate_axes]
        data["component_pairs"] = [asdict(p) for p in res.component_pairs]
        payload.append(data)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w") as fp:
        json.dump(payload, fp, indent=2)

    csv_path = destination.with_suffix(".csv")
    fieldnames = [
        "image_path",
        "label_true",
        "decision",
        "pair_gap_ratio",
        "pair_area_ratio",
        "pair_height_overlap",
        "axis_gap_ratio",
        "axis_coverage",
        "axis_left_median",
        "axis_right_median",
        "axis_symmetry",
    ]

    with csv_path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for res in results:
            pair = res.selected_pair
            axis = res.selected_measurement
            writer.writerow(
                {
                    "image_path": res.image_path,
                    "label_true": res.label_true,
                    "decision": res.decision,
                    "pair_gap_ratio": pair.gap_ratio if pair else None,
                    "pair_area_ratio": pair.area_ratio if pair else None,
                    "pair_height_overlap": pair.height_overlap_ratio if pair else None,
                    "axis_gap_ratio": axis.gap_ratio if axis else None,
                    "axis_coverage": axis.coverage if axis else None,
                    "axis_left_median": axis.left_median_pixels if axis else None,
                    "axis_right_median": axis.right_median_pixels if axis else None,
                    "axis_symmetry": axis.symmetry_score if axis else None,
                }
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate symmetry gap analysis")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path.cwd(),
        help="Directory containing 'open' and 'closed' folders",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("geometry_outputs"),
        help="Where to store visualisations and JSON outputs",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit of images per class for quicker experimentation",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_dataset(args.data_root, args.output_root, limit=args.limit)
    serialise_results(results, args.output_root / "summary.json")
    print(f"Saved JSON summary to {args.output_root / 'summary.json'}")


if __name__ == "__main__":
    main()


