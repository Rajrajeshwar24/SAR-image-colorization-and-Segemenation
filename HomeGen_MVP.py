"""
HomeGen_MVP
A single-file Python MVP that:
- Generates a synthetic dataset of "input area" JSONs (plot width, depth, rooms)
- For each input, creates a simple 2D floorplan SVG
- Builds a simple extruded 3D model (GLB/GLTF) from that floorplan

Files produced: ./output/{case_id}/{case_id}.svg  (2D)
               ./output/{case_id}/{case_id}.glb  (3D, GLB)
               ./dataset/synthetic_inputs.json

Requirements (install):
pip install numpy svgwrite trimesh pygltflib

Notes:
- This is an MVP, rule-based generator (no ML). It's "exclusive" in that it generates a synthetic dataset and artifacts for you locally.
- The 2D floorplans are simplified rectangles split into rooms using a deterministic partitioning algorithm.
- The 3D export uses trimesh to create box primitives and export a GLB file that can be opened in viewers supporting glTF (e.g. https://gltf-viewer.donmccurdy.com/ or Three.js).

How to run:
python HomeGen_MVP.py --generate-dataset 10 --outdir ./output
python HomeGen_MVP.py --build-all --outdir ./output

"""
import os
import json
import math
import argparse
from dataclasses import dataclass, asdict
from typing import List, Tuple

import numpy as np
import svgwrite
import trimesh

# -----------------------------
# Data classes
# -----------------------------
@dataclass
class PlotInput:
    id: str
    width_m: float    # width in meters
    depth_m: float    # depth in meters
    num_bedrooms: int
    num_bathrooms: int
    num_floors: int = 1
    style: str = "modern"

# -----------------------------
# Synthetic dataset generator
# -----------------------------
def generate_synthetic_dataset(n: int, seed: int = 42) -> List[PlotInput]:
    np.random.seed(seed)
    samples = []
    for i in range(n):
        # plot sizes between 40 m^2 and 400 m^2 (as rectangles)
        # choose width and depth so area is reasonable
        area = float(np.random.uniform(40, 400))
        aspect = float(np.random.uniform(0.6, 1.8))
        width = math.sqrt(area * aspect)
        depth = area / width

        bedrooms = int(np.random.choice([1,2,3,4], p=[0.15,0.45,0.3,0.1]))
        bathrooms = max(1, min(3, bedrooms - 1 + int(np.random.choice([0,1], p=[0.6,0.4]))))
        floors = int(np.random.choice([1,2], p=[0.8,0.2]))
        style = str(np.random.choice(["modern","contemporary","minimal","traditional"]))
        pid = f"case_{i:03d}"
        samples.append(PlotInput(id=pid, width_m=round(width,2), depth_m=round(depth,2),
                                 num_bedrooms=bedrooms, num_bathrooms=bathrooms, num_floors=floors, style=style))
    return samples

# -----------------------------
# Simple floorplan generator (2D SVG)
# - Layout strategy: allocate rooms in a greedy manner along the longer axis
# -----------------------------

def meters_to_px(meters: float, scale: float = 50.0) -> float:
    # default: 50 px per meter -> a 10m room is 500 px
    return meters * scale


def generate_floorplan_svg(plot: PlotInput, out_path: str, scale: float = 40.0) -> None:
    """Generates a simplistic floorplan SVG for the given plot.
    The algorithm is intentionally simple: it creates a bounding rectangle representing the plot/building footprint,
    then lays out rooms as slices along the longer axis. This is for demo / MVP purposes only.
    """
    width_px = meters_to_px(plot.width_m, scale=scale)
    depth_px = meters_to_px(plot.depth_m, scale=scale)

    dwg = svgwrite.Drawing(out_path, size=(f"{width_px}px", f"{depth_px}px"))
    # background
    dwg.add(dwg.rect(insert=(0,0), size=(width_px, depth_px), fill='#f7f7f7', stroke='black'))

    # simple room sizes (min sizes in meters)
    min_bed = 3.0
    min_bath = 1.8
    min_living = 3.5

    rooms = []  # list of (name, x, y, w, h)

    # We'll allocate a corridor strip of 1.2m along one side
    corridor_width = 1.2

    longer_is_width = plot.width_m >= plot.depth_m

    # compute room allocations in meters
    remaining_width = plot.width_m
    remaining_depth = plot.depth_m

    if longer_is_width:
        # split along width: create rooms left to right
        x = 0.0
        # allocate bedrooms first on left
        for b in range(plot.num_bedrooms):
            w = max(min_bed, plot.width_m * 0.15)
            h = plot.depth_m * 0.5
            rooms.append((f"bed_{b+1}", x, 0.0, w, plot.depth_m*0.5))
            x += w
        # bathrooms stacked on top/bottom of some bedroom areas
        for b in range(plot.num_bathrooms):
            w = max(min_bath, plot.width_m * 0.08)
            h = plot.depth_m * 0.25
            rooms.append((f"bath_{b+1}", x, 0.0, w, h))
            x += w
        # remaining area is living/kitchen
        if x < plot.width_m - 0.1:
            rooms.append(("living", x, 0.0, plot.width_m - x, plot.depth_m))
    else:
        # split along depth: top to bottom
        y = 0.0
        for b in range(plot.num_bedrooms):
            h = max(min_bed, plot.depth_m * 0.18)
            rooms.append((f"bed_{b+1}", 0.0, y, plot.width_m, h))
            y += h
        for b in range(plot.num_bathrooms):
            h = max(min_bath, plot.depth_m * 0.10)
            rooms.append((f"bath_{b+1}", 0.0, y, plot.width_m * 0.4, h))
            y += h
        if y < plot.depth_m - 0.1:
            rooms.append(("living", 0.0, y, plot.width_m, plot.depth_m - y))

    # draw rooms onto SVG
    for (name, rx, ry, rw, rh) in rooms:
        x_px = meters_to_px(rx, scale)
        y_px = meters_to_px(ry, scale)
        w_px = meters_to_px(rw, scale)
        h_px = meters_to_px(rh, scale)
        dwg.add(dwg.rect(insert=(x_px, y_px), size=(w_px, h_px), fill='none', stroke='black'))
        dwg.add(dwg.text(name, insert=(x_px + 6, y_px + 16), font_size=12))

    # annotate with overall dims
    dwg.add(dwg.text(f"{plot.width_m}m x {plot.depth_m}m", insert=(6, depth_px - 6), font_size=12))
    dwg.save()

# -----------------------------
# 3D model generator using trimesh
# -----------------------------

def generate_3d_from_floorplan(plot: PlotInput, out_path: str, height_m: float = 3.0, wall_thickness_m: float = 0.2) -> None:
    """Create a simple extruded building model: floor + walls + simple internal partitions from the floorplan algorithm.
    Exports a GLB (binary glTF) file.
    """
    # Create a scene
    scene = trimesh.Scene()

    # Floor (thin box)
    floor = trimesh.creation.box(extents=[plot.width_m, plot.depth_m, 0.05],
                                 transform=trimesh.transformations.translation_matrix([plot.width_m/2, plot.depth_m/2, -0.025]))
    floor.visual.vertex_colors = [200,200,200,255]
    scene.add_geometry(floor)

    # perimeter walls: create four boxes around edges
    # Each wall is a box of length and height
    # wall center coords and extents
    wt = wall_thickness_m
    h = height_m

    # left wall (along depth)
    left = trimesh.creation.box(extents=[wt, plot.depth_m, h],
                                transform=trimesh.transformations.translation_matrix([wt/2, plot.depth_m/2, h/2]))
    right = trimesh.creation.box(extents=[wt, plot.depth_m, h],
                                 transform=trimesh.transformations.translation_matrix([plot.width_m - wt/2, plot.depth_m/2, h/2]))
    top = trimesh.creation.box(extents=[plot.width_m, wt, h],
                               transform=trimesh.transformations.translation_matrix([plot.width_m/2, wt/2, h/2]))
    bottom = trimesh.creation.box(extents=[plot.width_m, wt, h],
                                  transform=trimesh.transformations.translation_matrix([plot.width_m/2, plot.depth_m - wt/2, h/2]))
    for g in [left, right, top, bottom]:
        g.visual.vertex_colors = [180,180,180,255]
        scene.add_geometry(g)

    # simple internal partitions: place a few thin walls depending on rooms logic used in SVG
    # For simplicity, re-run the floorplan split logic but only generate simple partitions
    longer_is_width = plot.width_m >= plot.depth_m
    if longer_is_width:
        x = 0.0
        # place bedroom partitions
        for b in range(plot.num_bedrooms):
            w = max(3.0, plot.width_m * 0.15)
            # interior wall at x + w
            x += w
            if x < plot.width_m - 0.1:
                wall = trimesh.creation.box(extents=[wt, plot.depth_m, h],
                                            transform=trimesh.transformations.translation_matrix([x, plot.depth_m/2, h/2]))
                wall.visual.vertex_colors = [220,200,200,255]
                scene.add_geometry(wall)
        # small bathroom partitions
        for b in range(plot.num_bathrooms):
            w = max(1.8, plot.width_m * 0.08)
            x += w
            if x < plot.width_m - 0.1:
                wall = trimesh.creation.box(extents=[wt, plot.depth_m*0.4, h],
                                            transform=trimesh.transformations.translation_matrix([x, plot.depth_m*0.2, h/2]))
                wall.visual.vertex_colors = [200,220,200,255]
                scene.add_geometry(wall)
    else:
        y = 0.0
        for b in range(plot.num_bedrooms):
            hroom = max(3.0, plot.depth_m * 0.18)
            y += hroom
            if y < plot.depth_m - 0.1:
                wall = trimesh.creation.box(extents=[plot.width_m, wt, height_m],
                                            transform=trimesh.transformations.translation_matrix([plot.width_m/2, y, height_m/2]))
                wall.visual.vertex_colors = [220,200,200,255]
                scene.add_geometry(wall)
        for b in range(plot.num_bathrooms):
            hroom = max(1.8, plot.depth_m * 0.10)
            y += hroom
            if y < plot.depth_m - 0.1:
                wall = trimesh.creation.box(extents=[plot.width_m*0.4, wt, height_m],
                                            transform=trimesh.transformations.translation_matrix([plot.width_m*0.2, y, height_m/2]))
                wall.visual.vertex_colors = [200,220,200,255]
                scene.add_geometry(wall)

    # Optional simple roof (flat slab)
    roof = trimesh.creation.box(extents=[plot.width_m, plot.depth_m, 0.05],
                                transform=trimesh.transformations.translation_matrix([plot.width_m/2, plot.depth_m/2, height_m + 0.025]))
    roof.visual.vertex_colors = [210,210,230,255]
    scene.add_geometry(roof)

    # Export scene as GLB
    # trimesh's export requires a combined Trimesh object; Scene.export will try to write to many formats including glb if pygltflib available
    glb = scene.export(file_type='glb')
    with open(out_path, 'wb') as f:
        f.write(glb)

# -----------------------------
# Utilities for I/O
# -----------------------------

def ensure_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

# -----------------------------
# Full pipeline runner
# -----------------------------

def build_all_from_dataset(dataset: List[PlotInput], outdir: str) -> None:
    ensure_dir(outdir)
    for item in dataset:
        case_dir = os.path.join(outdir, item.id)
        ensure_dir(case_dir)
        svg_path = os.path.join(case_dir, f"{item.id}.svg")
        glb_path = os.path.join(case_dir, f"{item.id}.glb")
        print(f"Generating {item.id} -> SVG + GLB")
        generate_floorplan_svg(item, svg_path)
        generate_3d_from_floorplan(item, glb_path)
    print("All artifacts generated.")

# -----------------------------
# CLI
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description="HomeGen MVP generator")
    parser.add_argument('--generate-dataset', type=int, help='Generate N synthetic dataset entries')
    parser.add_argument('--dataset-out', type=str, default='./dataset', help='Folder for dataset JSON')
    parser.add_argument('--build-all', action='store_true', help='Build artifacts for dataset found in dataset/synthetic_inputs.json')
    parser.add_argument('--outdir', type=str, default='./output', help='Output folder for artifacts')
    args = parser.parse_args()

    if args.generate_dataset:
        ensure_dir(args.dataset_out)
        samples = generate_synthetic_dataset(args.generate_dataset)
        json_path = os.path.join(args.dataset_out, 'synthetic_inputs.json')
        with open(json_path, 'w') as f:
            json.dump([asdict(s) for s in samples], f, indent=2)
        print(f"Saved {len(samples)} inputs to {json_path}")

    if args.build_all:
        json_path = os.path.join(args.dataset_out, 'synthetic_inputs.json')
        if not os.path.exists(json_path):
            print(f"Dataset not found at {json_path}. Run --generate-dataset first.")
            return
        with open(json_path, 'r') as f:
            loaded = json.load(f)
        dataset = [PlotInput(**d) for d in loaded]
        build_all_from_dataset(dataset, args.outdir)

if __name__ == '__main__':
    main()
