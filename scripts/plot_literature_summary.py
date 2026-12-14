#!/usr/bin/env python3
"""Generate six literature-summary panels and one combined PDF.

The script reads data/publications.csv and writes vector PDF files.
Run from the repository root or any other directory:
    python -B scripts/plot_literature_summary.py [--output DIRECTORY]
"""

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.transforms import ScaledTranslation
import pymupdf


ROOT = Path(__file__).resolve().parents[1]
PUBLICATION_CSV = ROOT / "data" / "publications.csv"
DEFAULT_OUTPUT = ROOT / "reproduced"
SUMMARY_PDF = "literature_summary.pdf"

PANELS = {
    "a": ("Publications_per_Year", "Publications per Year", 435, 49.8, 374.6, 30, 5, (0.20, 128/255, 0.80)),
    "b": ("Positioning_Methods", "Positioning Methods", 504, 94.675, 402.75, 12, 2, (0.490, 0.180, 0.561)),
    "c": ("All_Algorithms", "All Algorithms", 478, 68.800, 402.75, 25, 5, (0, 115/255, 189/255)),
    "d": ("Applications", "Applications", 513, 103.300, 402.75, 70, 10, (0.929, 0.690, 0.129)),
    "e": ("Sensors_Communication", "Sensors / Communication", 449, 39.550, 402.75, 35, 5, (0.490, 0.180, 0.902)),
    "f": ("ML_DL_Algorithms", "ML/DL Algorithms", 478, 68.800, 402.75, 12, 2, (0.302, 0.749, 0.929)),
}

LABEL_COLUMNS = {
    "b": "positioning_methods",
    "c": "algorithms",
    "d": "applications",
    "e": "sensors_communication",
    "f": "learning_algorithms",
}

POSITIONING_GROUPS = {
    "angle-based methods": ("aoa", "doa"),
    "fusion-based methods": ("sensor fusion", "cooperative", "federated learning"),
    "multilateration": ("trilateration", "multilateration"),
    "rss-based methods": ("rss", "rssi"),
    "time-based methods": ("toa", "tdoa", "twr", "tof"),
}
POSITIONING_MAP = {
    label: group
    for group, labels in POSITIONING_GROUPS.items()
    for label in labels
}

TEMPORAL_ALGORITHMS = {"kalman filter", "ekf", "ukf", "rts"}
DEEP_LEARNING_ALGORITHMS = {
    "cnn", "dnn", "lstm", "autoencoder", "gan", "mlp", "nn", "neural networks"
}
MACHINE_LEARNING_ALGORITHMS = {
    "regression", "svr", "knn", "random forest", "naive bayes", "classification",
    "clustering", "pattern recognition", "genetic algorithm", "ooc"
}

LEARNING_LABELS = {
    "cnn": "cnn",
    "dnn": "dnn",
    "lstm": "lstm",
    "autoencoder": "autoencoder",
    "gan": "gan",
    "mlp": "mlp",
    "nn": "nn (unspecified)",
    "neural networks": "nn (unspecified)",
    "knn": "k-nn",
    "regression": "regression",
    "svr": "svr",
    "random forest": "random forest",
    "naive bayes": "naive bayes",
    "classification": "classification",
    "clustering": "clustering",
    "pattern recognition": "pattern recognition",
    "genetic algorithm": "genetic algorithm",
    "ooc": "ooc",
    "quantum": "quantum",
    "ml": "ml (unspecified)",
    "dl": "dl (unspecified)",
}

ABBREVIATIONS = set(
    "ML DL CNN LSTM GAN FGO SLAM UWB BLE IMU LIDAR RSS RTT PDR IDS HAR CSI GNSS RFID VLC DNN NFC EEG".split()
)
DISPLAY_LABELS = {
    **{group: group.title() for group in POSITIONING_GROUPS},
    "rss-based methods": "RSS-Based Methods",
    "activity recognition (har)": "Activity Recognition (HAR)",
    "nn (unspecified)": "NN (General)",
    "k-nn": "k-NN",
    "5g": "5G",
    "mlp": "MLP",
    "wifi": "Wi-Fi",
    "wi-fi": "Wi-Fi",
    "wifi-rtt": "Wi-Fi RTT",
    "wi-fi rtt": "Wi-Fi RTT",
    "zigbee": "ZigBee",
    "lora": "LoRa",
    "lidar": "LiDAR",
    "security / ids": "Security / IDS",
    "industrial iot & robotics": "Industrial IoT & Robotics",
    "iot & connectivity": "IoT & Connectivity",
    "edge / fog / iot platforms": "Edge / Fog / IoT Platforms",
    "ml (unspecified)": "ML (unspecified)",
    "dl (unspecified)": "DL (unspecified)",
    "others": "Others",
}

INK = "#212121"


def display_label(label):
    if label in DISPLAY_LABELS:
        return DISPLAY_LABELS[label]
    return " ".join(
        word.upper() if word.upper() in ABBREVIATIONS else word.capitalize()
        for word in re.split(r"[\s/-]+", label)
    )


def read_publications(path):
    required = {
        "citation_key", "year", "positioning_methods", "algorithms", "applications",
        "sensors_communication", "learning_algorithms",
    }
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    if not rows:
        raise ValueError("The publication CSV contains no records.")

    keys = [row["citation_key"].strip() for row in rows]
    if any(not key for key in keys) or len(keys) != len(set(keys)):
        raise ValueError("Citation keys must be present and unique.")

    for row in rows:
        row["citation_key"] = row["citation_key"].strip()
        if not re.fullmatch(r"\d{4}", row["year"].strip()):
            raise ValueError(f"Invalid publication year for {row['citation_key']}.")
        row["year"] = row["year"].strip()
        for column in LABEL_COLUMNS.values():
            try:
                labels = json.loads(row[column] or "[]")
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {column} for {row['citation_key']}.") from exc
            if not isinstance(labels, list) or any(not isinstance(label, str) for label in labels):
                raise ValueError(f"{column} must contain a JSON array of text labels.")
            row[column] = [label.strip().casefold() for label in labels if label.strip()]
    return rows


def algorithm_group(label):
    if label in MACHINE_LEARNING_ALGORITHMS:
        return "ml"
    if label in DEEP_LEARNING_ALGORITHMS:
        return "dl"
    if label in TEMPORAL_ALGORITHMS:
        return "kalman filter"
    if label in {"least square", "least squares"}:
        return "least squares"
    return label


def learning_groups(labels):
    has_specific_model = bool(set(labels) - {"ml", "dl"})
    selected = [label for label in labels if label not in {"ml", "dl"} or not has_specific_model]
    return sorted({LEARNING_LABELS.get(label, label) for label in selected})


def category_tie_order(panel, category, first_seen):
    if panel == "b":
        group_order = list(POSITIONING_GROUPS)
        if category in group_order:
            return (0, group_order.index(category))
        if category == "others":
            return (2, 0)
        return (1, first_seen[category])
    if panel == "e":
        return (0, first_seen.get(category, len(first_seen)))
    return (0, display_label(category))


def panel_bars(publications, panel):
    if panel == "a":
        members = defaultdict(list)
        for row in publications:
            members[row["year"]].append(row["citation_key"])
        return [
            {
                "category": year,
                "display_label": year,
                "count": len(keys),
                "publication_keys": sorted(keys),
            }
            for year, keys in sorted(members.items(), key=lambda item: int(item[0]))
        ]

    column = LABEL_COLUMNS[panel]
    pairs = []
    first_seen = {}
    for row in publications:
        labels = row[column]
        if panel == "b":
            labels = [POSITIONING_MAP.get(label, label) for label in labels]
        elif panel == "c":
            labels = [algorithm_group(label) for label in labels]
        elif panel == "f":
            labels = learning_groups(labels)
        for label in dict.fromkeys(labels):
            if label not in first_seen:
                first_seen[label] = len(first_seen)
            pairs.append((row["citation_key"], label))

    category_members = defaultdict(set)
    for key, category in pairs:
        category_members[category].add(key)

    minimum = {"b": 3, "e": 3, "f": 2}.get(panel)
    if minimum:
        small = {category for category, keys in category_members.items() if len(keys) < minimum}
        pairs = [(key, "others" if category in small else category) for key, category in pairs]
        pairs = list(dict.fromkeys(pairs))

    members = defaultdict(set)
    for key, category in pairs:
        members[category].add(key)

    ordered = sorted(
        members,
        key=lambda category: (
            -len(members[category]),
            category_tie_order(panel, category, first_seen),
        ),
    )
    return [
        {
            "category": category,
            "display_label": display_label(category),
            "count": len(members[category]),
            "publication_keys": sorted(members[category]),
        }
        for category in ordered
    ]


def axis_limit(bars, minimum, step):
    return max(minimum, math.ceil(max(bar["count"] for bar in bars) / step) * step)


def plot_panel(panel, bars, destination):
    stem, title, width, left, axes_width, default_max, step, color = PANELS[panel]
    labels = [bar["display_label"] for bar in bars]
    counts = [bar["count"] for bar in bars]
    limit = axis_limit(bars, default_max, step)
    height = 297 if panel == "a" else 279
    fig = Figure(figsize=(width / 72, height / 72), facecolor="white")
    top, bottom = (13.4, 255.7) if panel == "a" else (12.178125, 254.803125)
    ax = fig.add_axes((left / width, (height - bottom) / height, axes_width / width, (bottom - top) / height))
    ax.set_axisbelow(True)
    ax.grid(color=INK, alpha=38 / 255, linewidth=0.5)
    ax.tick_params(direction="in", top=True, right=True, length=4, width=0.5, colors=INK, labelsize=9)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_edgecolor(INK)

    if panel == "a":
        patches = ax.bar(range(len(labels)), counts, width=0.8, color=color, edgecolor=INK, linewidth=0.5)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        ax.set_xlim(-0.9, len(labels) - 0.1)
        ax.set_ylim(0, limit)
        ax.set_yticks(range(0, limit + 1, step))
        ax.set_ylabel("Publications", fontsize=9.75)
        ax.set_xlabel("Year", fontsize=9.75, labelpad=1)
        ax.text(0.052, 0.93, f"Total: {sum(counts)}", transform=ax.transAxes, fontsize=10, fontweight="bold")
        for patch, count in zip(patches, counts, strict=True):
            on_top = count == limit
            ax.annotate(
                str(count),
                (patch.get_x() + patch.get_width() / 2, count),
                xytext=(0, -2 if on_top else 1.4),
                textcoords="offset points",
                va="top" if on_top else "bottom",
                ha="center",
                fontsize=8,
                color="white" if on_top else INK,
            )
    else:
        ax.barh(range(len(labels)), counts, height=0.8, color=color, edgecolor=INK, linewidth=0.5)
        ax.set_xticks(range(0, limit + 1, step))
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlim(0, limit)
        ax.set_ylim(len(labels) - 0.1, -0.9)
        ax.tick_params(axis="x", pad=11.05)
        ax.tick_params(axis="y", pad=2.7)
        for tick in ax.get_xticklabels():
            tick.set_verticalalignment("baseline")
        for tick in ax.get_yticklabels():
            label = tick.get_text()
            offset = {"Fusion-Based Methods": 1.3, "ML (unspecified)": 0.75}.get(label, 0)
            font_size = {
                "Activity Recognition (HAR)": 8,
                "Edge / Fog / IoT Platforms": 8.25,
                "Wi-Fi RTT": 8,
            }.get(label, 9)
            tick.set_fontsize(font_size)
            tick.set_verticalalignment("baseline")
            tick.set_transform(
                tick.get_transform()
                + ScaledTranslation(offset / 72, (-2.094 if font_size < 9 else -3) / 72, fig.dpi_scale_trans)
            )
        fig.text((left + axes_width / 2) / width, 1 - 277.228 / height, "Count",
                 ha="center", va="baseline", fontsize=9.75)

    fig.text((left + axes_width / 2) / width, 1 - 9 / height, f"{panel}) {title}",
             ha="center", va="baseline", fontsize=9.75, fontweight="bold")
    with destination.open("xb") as output:
        fig.savefig(output, format="pdf", metadata={"Title": f"{panel}) {title}", "CreationDate": None})


def combine_panels(files, destination):
    cell = 504
    gap = 18
    heights = []
    with pymupdf.open() as output:
        for index in range(0, len(files), 2):
            scaled = []
            for path in files[index:index + 2]:
                with pymupdf.open(path) as panel_doc:
                    scaled.append(cell * panel_doc[0].rect.height / panel_doc[0].rect.width)
            heights.append(max(scaled))
        page = output.new_page(width=2 * cell + gap, height=sum(heights) + 2 * gap)
        top = 0
        for row, height in enumerate(heights):
            for column in range(2):
                left = column * (cell + gap)
                with pymupdf.open(files[2 * row + column]) as panel_doc:
                    panel_height = cell * panel_doc[0].rect.height / panel_doc[0].rect.width
                    page.show_pdf_page(
                        pymupdf.Rect(left, top, left + cell, top + panel_height), panel_doc, 0
                    )
            top += height + gap
        output.set_metadata({"title": "Quantitative analysis of the wearable indoor localization literature"})
        with destination.open("xb") as handle:
            handle.write(output.tobytes(garbage=4, deflate=True))


def main():
    parser = argparse.ArgumentParser(description="Generate six literature-summary panels and one combined PDF.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Directory for generated PDF files.")
    args = parser.parse_args()

    publications = read_publications(PUBLICATION_CSV)
    args.output.mkdir(parents=True, exist_ok=True)
    names = [entry[0] + ".pdf" for entry in PANELS.values()]
    outputs = [*names, SUMMARY_PDF]
    existing = [name for name in outputs if (args.output / name).exists()]
    if existing:
        parser.error(f"Output files already exist in {args.output}: {', '.join(existing)}. Choose an empty directory.")

    installed_fonts = set(font_manager.get_font_names())
    font = next((name for name in ("Arial", "Liberation Sans") if name in installed_fonts), "Helvetica")
    with mpl.rc_context({
        "font.family": font,
        "text.color": INK,
        "text.parse_math": False,
        "pdf.fonttype": 42,
        "pdf.use14corefonts": font == "Helvetica",
        "savefig.bbox": None,
    }):
        for panel, name in zip(PANELS, names, strict=True):
            plot_panel(panel, panel_bars(publications, panel), args.output / name)

    combine_panels([args.output / name for name in names], args.output / SUMMARY_PDF)
    print(f"Rendered six panels and the combined figure in {args.output}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Literature summary: {exc}")
