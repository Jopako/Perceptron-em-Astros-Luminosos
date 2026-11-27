#!/usr/bin/env python3
"""Detecta fontes pontuais e associa artefatos a fontes muito brilhantes.

Estrutura esperada:
    projeto/
    ├── detectar_hotspots.py
    ├── images/                 # imagens originais
    └── imagensIdentificadas/   # PNGs e CSVs gerados

Execução:
    python3 detectar_hotspots.py
    python3 detectar_hotspots.py --threshold 12 --min-distance 4

Esta versão:
  1. Detecta picos locais com Difference of Gaussians (DoG).
  2. Detecta fontes muito brilhantes usando uma imagem suavizada.
  3. Associa picos próximos ao núcleo/halo de uma fonte brilhante.
  4. Procura suporte linear entre a fonte brilhante e um pico para reconhecer
     candidatos que provavelmente pertencem a um feixe de difração.
  5. Mantém os candidatos rejeitados/revisáveis no CSV, mas não os recomenda
     automaticamente para treinamento como estrelas.

IMPORTANTE: é um detector heurístico, não uma confirmação astronômica. Fontes
reais próximas a uma estrela brilhante podem exigir revisão manual.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def robust_noise_sigma(image: np.ndarray) -> float:
    """Estima o ruído por MAD, usando pixels abaixo do percentil 80."""
    values = image[np.isfinite(image)]
    if values.size == 0:
        return 0.0
    cutoff = np.percentile(values, 80)
    quiet = values[values <= cutoff]
    if quiet.size == 0:
        quiet = values
    median = float(np.median(quiet))
    mad = float(np.median(np.abs(quiet - median)))
    return 1.4826 * mad


def measure_candidate(
    response: np.ndarray,
    gray: np.ndarray,
    x: int,
    y: int,
    peak_response: float,
    threshold: float,
    patch_radius: int,
) -> dict:
    """Extrai medidas morfológicas de uma pequena região ao redor do pico."""
    height, width = response.shape
    x0 = max(0, x - patch_radius)
    x1 = min(width, x + patch_radius + 1)
    y0 = max(0, y - patch_radius)
    y1 = min(height, y + patch_radius + 1)

    patch_response = response[y0:y1, x0:x1]
    patch_gray = gray[y0:y1, x0:x1]
    local_x = x - x0
    local_y = y - y0

    core_threshold = max(threshold * 0.50, peak_response * 0.22, 1.0)
    core_binary = (patch_response >= core_threshold).astype(np.uint8)
    _, component_labels, _, _ = cv2.connectedComponentsWithStats(
        core_binary, connectivity=8
    )
    component_id = int(component_labels[local_y, local_x])

    if component_id > 0:
        core_mask = component_labels == component_id
    else:
        core_mask = np.zeros_like(core_binary, dtype=bool)
        core_mask[local_y, local_x] = True

    weights = np.where(
        core_mask, np.maximum(patch_response - core_threshold, 0.0), 0.0
    )
    if float(weights.sum()) <= 0:
        weights = core_mask.astype(np.float32)

    yy, xx = np.indices(weights.shape, dtype=np.float32)
    weight_sum = float(weights.sum())
    center_x_local = float((xx * weights).sum() / weight_sum)
    center_y_local = float((yy * weights).sum() / weight_sum)

    dx = xx - center_x_local
    dy = yy - center_y_local
    cov_xx = float((weights * dx * dx).sum() / weight_sum)
    cov_yy = float((weights * dy * dy).sum() / weight_sum)
    cov_xy = float((weights * dx * dy).sum() / weight_sum)
    eigenvalues = np.maximum(
        np.linalg.eigvalsh(np.array([[cov_xx, cov_xy], [cov_xy, cov_yy]])), 0.0
    )
    minor_sigma, major_sigma = np.sqrt(eigenvalues)
    fwhm_major = float(2.35482 * major_sigma)
    fwhm_minor = float(2.35482 * minor_sigma)
    elongation = (
        float(1.0 - minor_sigma / major_sigma)
        if major_sigma > 1e-9 else 0.0
    )

    core_area = int(core_mask.sum())
    contours, _ = cv2.findContours(
        core_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    perimeter = float(cv2.arcLength(contours[0], True)) if contours else 0.0
    circularity = (
        float(4.0 * np.pi * core_area / (perimeter * perimeter))
        if perimeter > 0 else 0.0
    )

    return {
        "x_centroid": float(x),
        "y_centroid": float(y),
        "peak_gray": float(patch_gray[local_y, local_x]),
        "peak_dog_response": float(peak_response),
        "local_mean_gray": float(patch_gray.mean()),
        "core_area_pixels": core_area,
        "core_flux_dog": float(weights.sum()),
        "fwhm_major_est_px": fwhm_major,
        "fwhm_minor_est_px": fwhm_minor,
        "elongation_est": elongation,
        "core_circularity_est": circularity,
        "bbox_x": int(x0),
        "bbox_y": int(y0),
        "bbox_width": int(x1 - x0),
        "bbox_height": int(y1 - y0),
    }


def detect_bright_sources(
    gray: np.ndarray,
    blur_sigma: float,
    minimum_blurred_intensity: float,
    percentile: float,
    minimum_area: int,
) -> list[dict]:
    """Detecta núcleos de fontes muito brilhantes na imagem suavizada.

    O blur torna o núcleo de uma estrela brilhante mais forte que os seus
    feixes estreitos. O centro é estimado por centróide ponderado, evitando
    escolher o pico isolado de um dos feixes como centro da fonte.
    """
    smoothed = cv2.GaussianBlur(gray, (0, 0), sigmaX=blur_sigma)
    threshold = max(
        float(minimum_blurred_intensity),
        float(np.percentile(smoothed, percentile)),
    )
    mask = (smoothed >= threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    sources: list[dict] = []
    for component_id in range(1, count):
        x, y, width, height, area = map(int, stats[component_id])
        if area < minimum_area:
            continue

        component_mask = labels[y:y + height, x:x + width] == component_id
        component_values = smoothed[y:y + height, x:x + width]
        weights = np.where(
            component_mask, np.maximum(component_values - threshold, 0.0), 0.0
        )
        weight_sum = float(weights.sum())
        if weight_sum <= 0:
            continue

        yy, xx = np.indices(weights.shape, dtype=np.float32)
        center_x = x + float((xx * weights).sum() / weight_sum)
        center_y = y + float((yy * weights).sum() / weight_sum)
        peak_smoothed = float(component_values[component_mask].max())

        # A escala fornece um raio inicial para a região do núcleo/halo próximo.
        # O limite evita que um halo grande engula estrelas vizinhas distantes.
        core_radius = float(np.clip(0.275 * max(width, height), 5.0, 32.0))
        halo_radius = float(max(30.0, core_radius * 3.0))
        sources.append({
            "x": center_x,
            "y": center_y,
            "core_radius": core_radius,
            "halo_radius": halo_radius,
            "bbox_width": width,
            "bbox_height": height,
            "component_area": area,
            "peak_smoothed": peak_smoothed,
        })

    sources.sort(key=lambda item: item["peak_smoothed"], reverse=True)
    for source_index, source in enumerate(sources, start=1):
        source["bright_source_id"] = f"S{source_index}"
    return sources


def sample_image(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Amostragem bilinear de coordenadas possivelmente fracionárias."""
    map_x = np.asarray(xs, dtype=np.float32).reshape(1, -1)
    map_y = np.asarray(ys, dtype=np.float32).reshape(1, -1)
    return cv2.remap(
        image, map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).ravel()


def measure_diffraction_support(
    gray: np.ndarray,
    source: dict,
    candidate: dict,
) -> tuple[float, float, float]:
    """Mede se existe uma estrutura linear entre uma fonte e um candidato.

    Compara a intensidade ao longo do segmento radial com faixas laterais.
    O resultado é uma evidência heurística de feixe, não uma identificação
    definitiva. Uma estrela real alinhada ao feixe pode continuar ambígua.
    """
    cx, cy = float(source["x"]), float(source["y"])
    x, y = float(candidate["x_centroid"]), float(candidate["y_centroid"])
    dx, dy = x - cx, y - cy
    distance = float(np.hypot(dx, dy))
    if distance <= 1e-6:
        return 0.0, 0.0, distance

    ux, uy = dx / distance, dy / distance
    px, py = -uy, ux
    start_radius = max(float(source["core_radius"]) + 3.0, 7.0)
    end_radius = distance - 4.0
    if end_radius - start_radius < 5.0:
        return 0.0, 0.0, distance

    radii = np.arange(start_radius, end_radius, 1.5, dtype=np.float32)
    xs = cx + ux * radii
    ys = cy + uy * radii
    center_values = sample_image(gray, xs, ys)

    # Compara com pixels de ambos os lados do feixe, evitando confundir um
    # halo largo e suave com uma linha estreita de difração.
    flank_samples = []
    for offset in (2.0, 3.0, 4.0, 5.0):
        flank_samples.append(sample_image(gray, xs + px * offset, ys + py * offset))
        flank_samples.append(sample_image(gray, xs - px * offset, ys - py * offset))
    flank_median = np.median(np.stack(flank_samples, axis=0), axis=0)
    contrast = center_values - flank_median

    supported = (contrast >= 8.0) & (center_values >= 18.0)
    support_fraction = float(np.mean(supported)) if supported.size else 0.0
    median_contrast = float(np.median(contrast[supported])) if np.any(supported) else 0.0
    average_line_brightness = float(np.mean(center_values)) if center_values.size else 0.0
    return support_fraction, median_contrast, distance


def detect_candidates(
    image_path: Path,
    threshold: float,
    min_distance: int,
    sigma_small: float,
    sigma_large: float,
    min_area: int,
    max_fwhm: float,
    max_elongation: float,
    anchor_blur_sigma: float,
    anchor_min_intensity: float,
    anchor_percentile: float,
    anchor_min_area: int,
    spike_max_distance: float,
    spike_min_support: float,
    spike_min_elongation: float,
) -> tuple[np.ndarray, list[dict], list[dict], float]:
    """Detecta máximos locais e os associa a fontes brilhantes/artifacts."""
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    blurred_small = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma_small)
    blurred_large = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma_large)
    response = np.maximum(blurred_small - blurred_large, 0.0)
    noise_sigma = robust_noise_sigma(response)
    effective_threshold = max(float(threshold), 4.0 * noise_sigma)

    neighborhood = 2 * min_distance + 1
    kernel = np.ones((neighborhood, neighborhood), dtype=np.uint8)
    local_maximum = cv2.dilate(response, kernel)
    peak_mask = (response >= effective_threshold) & (response >= local_maximum - 1e-5)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        peak_mask.astype(np.uint8), connectivity=8
    )

    raw_peaks: list[tuple[int, int, float]] = []
    for component_id in range(1, count):
        x, y, width, height, _ = map(int, stats[component_id])
        ys, xs = np.where(labels[y:y + height, x:x + width] == component_id)
        if xs.size == 0:
            continue
        values = response[y + ys, x + xs]
        best_index = int(np.argmax(values))
        raw_peaks.append((int(x + xs[best_index]), int(y + ys[best_index]), float(values[best_index])))

    raw_peaks.sort(key=lambda item: item[2], reverse=True)
    selected_peaks: list[tuple[int, int, float]] = []
    min_distance_squared = float(min_distance * min_distance)
    for peak in raw_peaks:
        px, py, _ = peak
        if any(
            (px - sx) ** 2 + (py - sy) ** 2 < min_distance_squared
            for sx, sy, _ in selected_peaks
        ):
            continue
        selected_peaks.append(peak)

    patch_radius = max(6, int(np.ceil(sigma_large * 1.5)))
    candidates: list[dict] = []
    for x, y, peak_response in selected_peaks:
        candidate = measure_candidate(
            response, gray, x, y, peak_response, effective_threshold, patch_radius
        )
        if candidate["core_area_pixels"] < min_area:
            continue

        compact = (
            candidate["fwhm_major_est_px"] <= max_fwhm
            and candidate["elongation_est"] <= max_elongation
        )
        candidate["morphology_status"] = (
            "compact_candidate" if compact else "extended_or_elongated_review"
        )
        candidate["detection_type"] = "isolated_point" if compact else "uncertain_shape"
        candidate["bright_source_id"] = ""
        candidate["distance_to_bright_source_px"] = ""
        candidate["diffraction_support"] = 0.0
        candidate["diffraction_contrast"] = 0.0
        candidate["training_recommendation"] = "eligible_after_manual_label" if compact else "review"
        candidate["manual_class_label"] = ""
        candidate["manual_review"] = "pending"
        candidate["display_on_image"] = True
        candidates.append(candidate)

    bright_sources = detect_bright_sources(
        gray,
        anchor_blur_sigma,
        anchor_min_intensity,
        anchor_percentile,
        anchor_min_area,
    )

    # Classifica os picos em relação à fonte brilhante mais próxima.
    for candidate in candidates:
        closest_source = None
        closest_distance = float("inf")
        for source in bright_sources:
            distance = float(np.hypot(
                candidate["x_centroid"] - source["x"],
                candidate["y_centroid"] - source["y"],
            ))
            if distance < closest_distance:
                closest_source = source
                closest_distance = distance

        if closest_source is None or closest_distance > spike_max_distance:
            continue

        support, contrast, distance = measure_diffraction_support(
            gray, closest_source, candidate
        )
        candidate["bright_source_id"] = closest_source["bright_source_id"]
        candidate["distance_to_bright_source_px"] = distance
        candidate["diffraction_support"] = support
        candidate["diffraction_contrast"] = contrast

        # O núcleo/halo interno gera vários máximos locais da mesma fonte.
        # Eles ficam registrados no CSV, mas deixam de ser pontos independentes.
        core_fragment_radius = max(15.0, closest_source["core_radius"] * 2.0 + 2.0)
        if distance <= core_fragment_radius:
            candidate["detection_type"] = "bright_source_core_fragment"
            candidate["training_recommendation"] = "review"
            candidate["manual_review"] = "review_associated_with_bright_source"
            candidate["display_on_image"] = False
            continue

        # Um feixe deve ter suporte linear claro e também algum alongamento
        # local. Isso reduz o risco de apagar uma estrela pontual sobre o feixe.
        if (
            distance <= spike_max_distance
            and support >= spike_min_support
            and contrast >= 8.0
            and candidate["elongation_est"] >= spike_min_elongation
        ):
            candidate["detection_type"] = "diffraction_spike"
            candidate["training_recommendation"] = "no"
            candidate["manual_review"] = "review_diffraction_artifact"
            candidate["display_on_image"] = True
            continue

        if distance <= closest_source["halo_radius"]:
            candidate["detection_type"] = "halo_or_near_source_review"
            candidate["training_recommendation"] = "review"
            candidate["manual_review"] = "review_near_bright_source"
            candidate["display_on_image"] = True

    # Cada fonte brilhante é representada por um único registro central.
    for source in bright_sources:
        x = int(round(source["x"]))
        y = int(round(source["y"]))
        height, width = response.shape
        x0, x1 = max(0, x - 2), min(width, x + 3)
        y0, y1 = max(0, y - 2), min(height, y + 3)
        peak_response = float(response[y0:y1, x0:x1].max())
        anchor_row = measure_candidate(
            response, gray, x, y, peak_response, effective_threshold, patch_radius
        )
        anchor_row.update({
            "detection_type": "bright_source_core",
            "morphology_status": "bright_source_anchor",
            "bright_source_id": source["bright_source_id"],
            "distance_to_bright_source_px": 0.0,
            "diffraction_support": 0.0,
            "diffraction_contrast": 0.0,
            "training_recommendation": "review",
            "manual_class_label": "",
            "manual_review": "pending_source_classification",
            "display_on_image": True,
            "source_core_radius_px": source["core_radius"],
            "source_halo_radius_px": source["halo_radius"],
        })
        candidates.append(anchor_row)

    # Campos específicos das fontes nas demais linhas, mantendo CSV retangular.
    for candidate in candidates:
        candidate.setdefault("source_core_radius_px", "")
        candidate.setdefault("source_halo_radius_px", "")

    candidates.sort(key=lambda item: (item["y_centroid"], item["x_centroid"]))
    for hotspot_id, candidate in enumerate(candidates, start=1):
        candidate["hotspot_id"] = hotspot_id

    return rgb, candidates, bright_sources, effective_threshold


def save_outputs(
    rgb: np.ndarray,
    candidates: list[dict],
    bright_sources: list[dict],
    prefix: Path,
    effective_threshold: float,
) -> tuple[Path, Path]:
    annotated = rgb.copy()
    counts: dict[str, int] = {}
    colors = {
        "isolated_point": (0, 255, 100),
        "uncertain_shape": (70, 170, 255),
        "diffraction_spike": (255, 145, 0),
        "halo_or_near_source_review": (255, 220, 0),
        "bright_source_core": (255, 70, 220),
    }

    for candidate in candidates:
        detection_type = candidate["detection_type"]
        counts[detection_type] = counts.get(detection_type, 0) + 1
        if not candidate.get("display_on_image", True):
            continue

        center_x = int(round(candidate["x_centroid"]))
        center_y = int(round(candidate["y_centroid"]))
        color = colors.get(detection_type, (70, 170, 255))

        if detection_type == "bright_source_core":
            radius = max(10, int(round(candidate.get("source_core_radius_px", 8))))
            cv2.circle(annotated, (center_x, center_y), radius, color, 2, cv2.LINE_AA)
            label = str(candidate["bright_source_id"])
        elif detection_type == "diffraction_spike":
            radius = 5
            cv2.circle(annotated, (center_x, center_y), radius, color, 1, cv2.LINE_AA)
            cv2.line(
                annotated,
                (center_x - 3, center_y - 3),
                (center_x + 3, center_y + 3),
                color, 1, cv2.LINE_AA,
            )
            label = str(candidate["hotspot_id"])
        else:
            radius = 6
            cv2.circle(annotated, (center_x, center_y), radius, color, 1, cv2.LINE_AA)
            label = str(candidate["hotspot_id"])

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.30
        thickness = 1
        (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, thickness)
        text_x = min(max(center_x + radius + 1, 1), annotated.shape[1] - text_width - 2)
        text_y = min(max(center_y - radius - 2, text_height + 2), annotated.shape[0] - baseline - 1)
        cv2.rectangle(
            annotated,
            (text_x - 1, text_y - text_height - 1),
            (text_x + text_width + 1, text_y + baseline),
            (0, 0, 0), -1,
        )
        cv2.putText(
            annotated, label, (text_x, text_y), font, scale,
            (255, 240, 0), thickness, cv2.LINE_AA,
        )

    # Legenda compacta.
    legend_lines = [
        ("Pontos isolados", colors["isolated_point"]),
        ("Feixes de difracao", colors["diffraction_spike"]),
        ("Halo / revisar", colors["halo_or_near_source_review"]),
        ("Nucleo de fonte brilhante", colors["bright_source_core"]),
    ]
    legend_height = 12 + 16 * len(legend_lines)
    cv2.rectangle(annotated, (8, 8), (245, legend_height), (0, 0, 0), -1)
    for index, (text, color) in enumerate(legend_lines):
        y = 24 + index * 16
        cv2.circle(annotated, (17, y - 4), 4, color, 1, cv2.LINE_AA)
        cv2.putText(
            annotated, text, (28, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.36, color, 1, cv2.LINE_AA,
        )

    image_path = prefix.with_name(prefix.name + "_annotated.png")
    csv_path = prefix.with_suffix(".csv")
    image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_path), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

    fieldnames = [
        "hotspot_id", "x_centroid", "y_centroid", "peak_gray", "peak_dog_response",
        "local_mean_gray", "core_area_pixels", "core_flux_dog", "fwhm_major_est_px",
        "fwhm_minor_est_px", "elongation_est", "core_circularity_est", "bbox_x", "bbox_y",
        "bbox_width", "bbox_height", "morphology_status", "detection_type",
        "bright_source_id", "distance_to_bright_source_px", "diffraction_support",
        "diffraction_contrast", "source_core_radius_px", "source_halo_radius_px",
        "training_recommendation", "manual_class_label", "manual_review", "display_on_image",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for candidate in candidates:
            writer.writerow({
                key: round(value, 4) if isinstance(value, float) else value
                for key, value in candidate.items()
            })

    return image_path, csv_path


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Detecta hotspots e associa feixes/halos a fontes brilhantes."
    )
    parser.add_argument("--images-dir", type=Path, default=base_dir / "images",
                        help="Pasta de entrada (padrão: images/).")
    parser.add_argument("--output-dir", type=Path, default=base_dir / "imagensIdentificadas",
                        help="Pasta de saída (padrão: imagensIdentificadas/).")
    parser.add_argument("--threshold", type=float, default=12.0,
                        help="Contraste mínimo na resposta DoG (padrão: 12).")
    parser.add_argument("--min-distance", type=int, default=4,
                        help="Distância mínima entre picos em pixels (padrão: 4).")
    parser.add_argument("--sigma-small", type=float, default=1.0,
                        help="Escala pequena do filtro DoG (padrão: 1.0).")
    parser.add_argument("--sigma-large", type=float, default=4.0,
                        help="Escala grande do filtro DoG (padrão: 4.0).")
    parser.add_argument("--min-area", type=int, default=2,
                        help="Área mínima do núcleo do candidato (padrão: 2).")
    parser.add_argument("--max-fwhm", type=float, default=8.0,
                        help="FWHM máximo de um candidato compacto (padrão: 8).")
    parser.add_argument("--max-elongation", type=float, default=0.80,
                        help="Alongamento máximo de candidato compacto (padrão: 0.80).")
    parser.add_argument("--anchor-blur-sigma", type=float, default=8.0,
                        help="Suavização para localizar fontes brilhantes (padrão: 8).")
    parser.add_argument("--anchor-min-intensity", type=float, default=60.0,
                        help="Intensidade mínima suavizada para âncoras (padrão: 60).")
    parser.add_argument("--anchor-percentile", type=float, default=99.95,
                        help="Percentil para localizar fontes brilhantes (padrão: 99.95).")
    parser.add_argument("--anchor-min-area", type=int, default=40,
                        help="Área mínima da região suavizada (padrão: 40).")
    parser.add_argument("--spike-max-distance", type=float, default=220.0,
                        help="Distância máxima para procurar feixes (padrão: 220 px).")
    parser.add_argument("--spike-min-support", type=float, default=0.55,
                        help="Suporte linear mínimo para marcar feixe (padrão: 0.55).")
    parser.add_argument("--spike-min-elongation", type=float, default=0.15,
                        help="Alongamento mínimo para marcar feixe (padrão: 0.15).")
    args = parser.parse_args()

    if args.threshold <= 0 or args.min_distance < 1 or args.min_area < 1:
        parser.error("threshold, min-distance e min-area devem ser positivos.")
    if args.sigma_small <= 0 or args.sigma_large <= args.sigma_small:
        parser.error("Use sigma-large maior que sigma-small, ambos positivos.")
    if args.max_fwhm <= 0 or not 0 <= args.max_elongation <= 1:
        parser.error("Parâmetros morfológicos fora do intervalo permitido.")
    if args.anchor_blur_sigma <= 0 or args.anchor_min_area < 1:
        parser.error("Parâmetros de âncora inválidos.")
    if not 0 < args.anchor_percentile < 100:
        parser.error("anchor-percentile deve estar entre 0 e 100.")
    if args.spike_max_distance <= 0 or not 0 <= args.spike_min_support <= 1:
        parser.error("Parâmetros de difração inválidos.")
    if not 0 <= args.spike_min_elongation <= 1:
        parser.error("spike-min-elongation deve estar entre 0 e 1.")

    args.images_dir.mkdir(parents=True, exist_ok=True)
    extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    image_files = sorted(
        (p for p in args.images_dir.iterdir() if p.is_file() and p.suffix.lower() in extensions),
        key=lambda p: p.name.lower(),
    )
    if not image_files:
        print(f"Nenhuma imagem encontrada em: {args.images_dir}")
        print("Coloque PNG, JPG, JPEG, WebP, BMP ou TIFF nessa pasta.")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem_counts: dict[str, int] = {}
    for path in image_files:
        stem_counts[path.stem.lower()] = stem_counts.get(path.stem.lower(), 0) + 1

    total_rows = 0
    total_points = 0
    total_spikes = 0
    failed = 0
    print(f"Imagens encontradas: {len(image_files)}")
    print(f"Pasta de saída: {args.output_dir}")

    for index, image_file in enumerate(image_files, start=1):
        try:
            rgb, candidates, bright_sources, effective_threshold = detect_candidates(
                image_file,
                args.threshold,
                args.min_distance,
                args.sigma_small,
                args.sigma_large,
                args.min_area,
                args.max_fwhm,
                args.max_elongation,
                args.anchor_blur_sigma,
                args.anchor_min_intensity,
                args.anchor_percentile,
                args.anchor_min_area,
                args.spike_max_distance,
                args.spike_min_support,
                args.spike_min_elongation,
            )

            output_stem = image_file.stem
            if stem_counts[image_file.stem.lower()] > 1:
                output_stem = f"{output_stem}_{image_file.suffix.lstrip('.').lower()}"
            prefix = args.output_dir / output_stem
            annotated_path, csv_path = save_outputs(
                rgb, candidates, bright_sources, prefix, effective_threshold
            )

            counts: dict[str, int] = {}
            for candidate in candidates:
                kind = candidate["detection_type"]
                counts[kind] = counts.get(kind, 0) + 1
            total_rows += len(candidates)
            total_points += counts.get("isolated_point", 0)
            total_spikes += counts.get("diffraction_spike", 0)

            print(f"\n[{index}/{len(image_files)}] {image_file.name}")
            print(f"  Fontes brilhantes agrupadas: {len(bright_sources)}")
            print(f"  Pontos isolados candidatos: {counts.get('isolated_point', 0)}")
            print(f"  Feixes de difração associados: {counts.get('diffraction_spike', 0)}")
            print(f"  Picos associados ao núcleo: {counts.get('bright_source_core_fragment', 0)}")
            print(f"  Halo/perto de fonte para revisão: {counts.get('halo_or_near_source_review', 0)}")
            print(f"  Formas incertas: {counts.get('uncertain_shape', 0)}")
            print(f"  Limiar DoG efetivo: {effective_threshold:.2f}")
            print(f"  Imagem: {annotated_path}")
            print(f"  CSV: {csv_path}")
        except Exception as error:
            failed += 1
            print(f"\nErro ao processar {image_file.name}: {error}")

    print("\nResumo")
    print(f"  Imagens processadas: {len(image_files) - failed}/{len(image_files)}")
    print(f"  Linhas no CSV: {total_rows}")
    print(f"  Pontos isolados candidatos: {total_points}")
    print(f"  Feixes associados: {total_spikes}")
    if failed:
        print(f"  Falhas: {failed}")


if __name__ == "__main__":
    main()
