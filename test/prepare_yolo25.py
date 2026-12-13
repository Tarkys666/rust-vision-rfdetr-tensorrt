#!/usr/bin/env python3
"""
Convert the 57-class raw_json Rust dataset into a clean, balanced 25-class
train/val YOLO dataset without modifying the original 57-class raw labels.
"""

from __future__ import annotations

import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DATASET = BASE_DIR / "dataset"
OUT_DATASET = BASE_DIR / "dataset_25class"

CLASSES_25 = [
    "player",            # 0: player + scientist
    "sleeper",           # 1: sleeper
    "tree",              # 2: tree
    "ore_node",          # 3: stone_node + metal_node + sulfur_node
    "rock",              # 4: rock
    "harvestable_plant", # 5: hemp + collectible
    "building",          # 6: building_exterior
    "wall",              # 7: wall
    "external_defense",  # 8: high_external_wall + barricade
    "door_closed",       # 9: door_closed
    "door_open",         # 10: door_open
    "window_bar",        # 11: window_bar
    "ladder_stairs",     # 12: ladder_or_stairs
    "lock",              # 13: lock
    "turret_trap",       # 14: auto_turret + sam_site + trap + cctv_camera
    "base_storage",      # 15: tool_cupboard + storage_box + sleeping_bag
    "base_station",      # 16: furnace + campfire_or_bbq + workbench + crafting_table + oil_refinery + recycler + vending_machine + planter_or_water
    "power_gen",         # 17: power_gen
    "barrel",            # 18: barrel + oil_barrel
    "loot_crate",        # 19: loot_crate + military_elite_crate + locked_or_airdrop_crate
    "road_sign",         # 20: road_sign
    "item_drop",         # 21: item_drop
    "vehicle",           # 22: car + helicopter + patrol_or_chinook + boat_or_sub + train_or_workcart + bike_or_balloon + bradley_apc
    "held_weapon",       # 23: held_gun + held_explosive
    "held_tool",         # 24: held_tool + held_medical
]

NAME_TO_NEW_ID = {name: i for i, name in enumerate(CLASSES_25)}

OLD_NAME_MAP = {
    "player": "player",
    "scientist": "player",
    "sleeper": "sleeper",
    "tree": "tree",
    "stone_node": "ore_node",
    "metal_node": "ore_node",
    "sulfur_node": "ore_node",
    "rock": "rock",
    "hemp": "harvestable_plant",
    "collectible": "harvestable_plant",
    "building_exterior": "building",
    "wall": "wall",
    "high_external_wall": "external_defense",
    "barricade": "external_defense",
    "door_closed": "door_closed",
    "door_open": "door_open",
    "window_bar": "window_bar",
    "ladder_or_stairs": "ladder_stairs",
    "lock": "lock",
    "auto_turret": "turret_trap",
    "sam_site": "turret_trap",
    "trap": "turret_trap",
    "cctv_camera": "turret_trap",
    "tool_cupboard": "base_storage",
    "storage_box": "base_storage",
    "sleeping_bag": "base_storage",
    "furnace": "base_station",
    "campfire_or_bbq": "base_station",
    "workbench": "base_station",
    "crafting_table": "base_station",
    "oil_refinery": "base_station",
    "recycler": "base_station",
    "vending_machine": "base_station",
    "planter_or_water": "base_station",
    "power_gen": "power_gen",
    "barrel": "barrel",
    "oil_barrel": "barrel",
    "loot_crate": "loot_crate",
    "military_elite_crate": "loot_crate",
    "locked_or_airdrop_crate": "loot_crate",
    "road_sign": "road_sign",
    "item_drop": "item_drop",
    "car": "vehicle",
    "helicopter": "vehicle",
    "patrol_or_chinook": "vehicle",
    "boat_or_sub": "vehicle",
    "train_or_workcart": "vehicle",
    "bike_or_balloon": "vehicle",
    "bradley_apc": "vehicle",
    "held_gun": "held_weapon",
    "held_explosive": "held_weapon",
    "held_tool": "held_tool",
    "held_medical": "held_tool",
}


def main() -> int:
    rng = random.Random(42)
    raw_dir = RAW_DATASET / "raw_json"
    img_dir = RAW_DATASET / "images"

    if OUT_DATASET.exists():
        shutil.rmtree(OUT_DATASET)
    for split in ("train", "val"):
        (OUT_DATASET / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DATASET / "labels" / split).mkdir(parents=True, exist_ok=True)

    positive_samples: list[tuple[Path, list[tuple[int, float, float, float, float]]]] = []
    negative_samples: list[Path] = []
    total_counts: Counter[int] = Counter()

    for jf in sorted(raw_dir.glob("*.json")):
        if jf.name.endswith("_error.json"):
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        img_path = img_dir / data["image"]
        if not img_path.exists():
            continue

        mapped_boxes: list[tuple[int, float, float, float, float]] = []
        for det in data.get("detections", []):
            old_name = det.get("class_name", "")
            new_name = OLD_NAME_MAP.get(old_name)
            if not new_name:
                continue
            cid = NAME_TO_NEW_ID[new_name]
            x1, y1, x2, y2 = det["x1"] / 1000.0, det["y1"] / 1000.0, det["x2"] / 1000.0, det["y2"] / 1000.0
            xc = max(0.0, min(1.0, (x1 + x2) / 2.0))
            yc = max(0.0, min(1.0, (y1 + y2) / 2.0))
            bw = max(0.001, min(1.0, x2 - x1))
            bh = max(0.001, min(1.0, y2 - y1))
            mapped_boxes.append((cid, xc, yc, bw, bh))
            total_counts[cid] += 1

        if mapped_boxes:
            positive_samples.append((img_path, mapped_boxes))
        else:
            negative_samples.append(img_path)

    # Keep ~10 negative (menu/empty) frames so YOLO learns not to false-positive on menus
    rng.shuffle(negative_samples)
    kept_negatives = negative_samples[:10]

    # Balanced stratified split (~15% val) that NEVER starves any class in train
    val_target = max(1, int(round(len(positive_samples) * 0.15)))
    val_class_counts: Counter[int] = Counter()
    val_indices: set[int] = set()

    # Pass 1: give every class at least ~15-20% val without ever exceeding 30% of any class in val
    indexed = list(enumerate(positive_samples))
    rng.shuffle(indexed)
    indexed.sort(key=lambda pair: min(total_counts[b[0]] for b in pair[1][1]))

    for idx, (_, boxes) in indexed:
        if len(val_indices) >= val_target:
            break
        img_counts = Counter(b[0] for b in boxes)
        # Never let val take > 30% of any class
        would_starve = any(
            val_class_counts[c] + cnt > max(1, int(total_counts[c] * 0.30))
            for c, cnt in img_counts.items()
        )
        if would_starve:
            continue
        needs_val = any(
            val_class_counts[c] < max(1, int(round(total_counts[c] * 0.15)))
            for c in img_counts
        )
        if needs_val:
            val_indices.add(idx)
            val_class_counts.update(img_counts)

    # Pass 2: fill remaining val slots randomly while respecting the 35% cap
    remaining = [i for i in range(len(positive_samples)) if i not in val_indices]
    rng.shuffle(remaining)
    for idx in remaining:
        if len(val_indices) >= val_target:
            break
        img_counts = Counter(b[0] for b in positive_samples[idx][1])
        would_starve = any(
            val_class_counts[c] + cnt > max(2, int(total_counts[c] * 0.35))
            for c, cnt in img_counts.items()
        )
        if not would_starve:
            val_indices.add(idx)
            val_class_counts.update(img_counts)

    split_stats = defaultdict(Counter)

    def write_sample(split: str, img_path: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
        shutil.copy2(img_path, OUT_DATASET / "images" / split / img_path.name)
        lines = [f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cid, xc, yc, bw, bh in boxes]
        (OUT_DATASET / "labels" / split / f"{img_path.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )
        for cid, *_ in boxes:
            split_stats[split][cid] += 1

    train_n = val_n = 0
    for idx, (img_path, boxes) in enumerate(positive_samples):
        split = "val" if idx in val_indices else "train"
        write_sample(split, img_path, boxes)
        if split == "val":
            val_n += 1
        else:
            train_n += 1

    for i, img_path in enumerate(kept_negatives):
        split = "val" if i < 2 else "train"
        write_sample(split, img_path, [])
        if split == "val":
            val_n += 1
        else:
            train_n += 1

    # Write data.yaml, classes.txt, class_map.json
    yaml_lines = [
        f"path: {OUT_DATASET.as_posix()}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {len(CLASSES_25)}",
        "names:",
    ]
    for i, name in enumerate(CLASSES_25):
        yaml_lines.append(f"  {i}: {name}")
    (OUT_DATASET / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    (OUT_DATASET / "classes.txt").write_text("\n".join(CLASSES_25) + "\n", encoding="utf-8")
    (OUT_DATASET / "class_map.json").write_text(
        json.dumps({"classes_25": CLASSES_25, "old_to_new": OLD_NAME_MAP}, indent=2),
        encoding="utf-8",
    )

    print(f"Prepared 25-class YOLO dataset at: {OUT_DATASET}")
    print(f"Images: train={train_n} | val={val_n} (kept {len(kept_negatives)} negative menu frames, skipped {len(negative_samples) - len(kept_negatives)} extra empty frames)")
    print(f"Total boxes: {sum(total_counts.values())} across {len(CLASSES_25)} classes\n")
    print(f"{'ID':>2}  {'Class':<18} {'Train':>6} {'Val':>5} {'Total':>6}")
    print("-" * 42)
    for i, name in enumerate(CLASSES_25):
        tr = split_stats["train"][i]
        va = split_stats["val"][i]
        print(f"{i:2d}  {name:<18} {tr:6d} {va:5d} {tr + va:6d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
