# isolate process_view for testing speedups:

import argparse
import os
import re
import csv
from glob import glob
from collections import defaultdict

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox


OBJ_RE   = re.compile(r"^theta(\d+)_phi(\d+)_obj(\d+)_color\.png$")
SCENE_RE = re.compile(r"^theta(\d+)_phi(\d+)_scene\.png$")

PATH_TO_OBJ = "./png_out2/41_obj004.png"
PATH_TO_SCENE = "./png_out2/41_scene.png"

# helpers:
def load_rgb_and_mask(path, threshold=0):
    """
    Load an image as RGB (uint8) and a boolean mask where any channel > threshold.
    Assumes black background, colored object.
    """
    img = Image.open(path).convert("RGB")
    # print(img)
    rgb = np.asarray(img, dtype=np.uint8)
    # print(rgb.shape)
    mask = (rgb > threshold).any(axis=2)
    # print(mask.shape)
    return rgb, mask




# optimize this
def process_view(view_key, obj_list, scene_path, threshold, out_dir, dpi, max_cols):
    """
    Process a single viewpoint:
      - obj_list is [(obj_id, path), ...] in bottom->top order
      - scene_path is the ground-truth scene image to show as overlay
      - returns (per_object_pcts, per_view_average, per_view_std, num_objects, figure_path, per_object_rows, view_row)
    """
    files = [p for _, p in obj_list]

    # Load RGB & masks for objects
    rgb_images, masks = [], []
    for fp in files:
        rgb, m = load_rgb_and_mask(fp, threshold=threshold)
        rgb_images.append(rgb)
        masks.append(m)

    # Consistency check (objects)
    H, W, _ = rgb_images[0].shape
    for i, (rgb, m) in enumerate(zip(rgb_images, masks)):
        if rgb.shape != (H, W, 3) or m.shape != (H, W):
            raise ValueError(f"All images in view {view_key} must be same size. "
                             f"{files[i]} has {rgb.shape}, mask {m.shape}, expected {(H, W, 3)}")



    # Load scene overlay
    scene_img = Image.open(scene_path).convert("RGB")
    scene_rgb = np.asarray(scene_img, dtype=np.uint8)
    if scene_rgb.shape != (H, W, 3):
        raise ValueError(
            f"Scene image size mismatch for view {view_key}. "
            f"Scene {os.path.basename(scene_path)} has {scene_rgb.shape}, expected {(H, W, 3)}"
        )

    # Determine a representative RGB color for each object image (most common non-black)
    obj_colors = []
    for rgb in rgb_images:
        pixels = rgb.reshape(-1, 3)
        mask_nonblack = np.any(pixels != 0, axis=1)
        if not mask_nonblack.any():
            # no colored pixels found (empty object image)
            obj_colors.append(np.array([0, 0, 0], dtype=np.uint8))
            continue
        nonblack_pixels = pixels[mask_nonblack]
        # sample if very large for speed
        if nonblack_pixels.shape[0] > 200000:
            idx = np.random.choice(nonblack_pixels.shape[0], 200000, replace=False)
            sample = nonblack_pixels[idx]
        else:
            sample = nonblack_pixels
        colors, counts = np.unique(sample.reshape(-1, 3), axis=0, return_counts=True)
        mode_color = colors[np.argmax(counts)].astype(np.uint8)
        obj_colors.append(mode_color)

    # Optional color tolerance for anti-aliased edges; set tol=0 for exact match
    tol = 0






    # calculation:
    scene_rgb_int = scene_rgb.astype(np.int32)
    occlusion_pct = []

    # print(masks)
    # print(obj_colors)
    # print(list(zip(masks, obj_colors)))

    # pair the object with its color
    #   (though note at this point each object is a boolean mask)
    for m_bool, color in zip(masks, obj_colors): # m_bool = boolean mask via np.all(), obj_colors will be the pixels where the object lies

        # print(m_bool.shape)
        # print(color.shape)

        # pixel count of just the object
        total = int(m_bool.sum())

        if total == 0:
            occlusion_pct.append(0.0)
            continue

        # find where pixels match the object color
        if tol == 0:
            scene_matches = np.all(scene_rgb == color, axis=2)
        else:
            # anti-alias mode
            diff = scene_rgb_int - color.astype(np.int32)
            dist = np.sqrt((diff ** 2).sum(axis=2))
            scene_matches = dist <= tol


        # create a tensor where everything is false except for where:
        #   x,y coords in boolean mask of OBJECT is True
        #   AND
        #   x,y coords in boolean mask of the SCENE is False
        occluded_mask = m_bool & (~scene_matches)

        # percentage calculation
        occluded = int(occluded_mask.sum())
        pct = (occluded / total * 100.0)
        occlusion_pct.append(pct)

        # print(occluded)
        # print(total)
        # print(pct)








    # Sanity warning: if an object's color never appears in the scene overlay, print a warning
    for i, color in enumerate(obj_colors):
        if not np.any(np.all(scene_rgb == color, axis=2)):
            print(f"[warn] object file {os.path.basename(files[i])}: color {color.tolist()} not present in scene overlay — check naming/UID consistency.")

    # compute per-view std
    view_avg = float(np.mean(occlusion_pct)) if occlusion_pct else 0.0
    view_std = float(np.std(occlusion_pct)) if occlusion_pct else 0.0

    # Output figure path
    th, ph = view_key
    out_name = f"theta{th}_phi{ph}_occlusion.png"
    fig_path = os.path.join(out_dir, out_name)

    # Report figure (overlay = SCENE)

    # TODO: double check if this is necessary??
    # make_report_figure(
    #     rgb_images=rgb_images,
    #     filenames=files,
    #     occlusion_pct=occlusion_pct,
    #     scene_overlay_rgb=scene_rgb,
    #     out_path=fig_path,
    #     dpi=dpi,
    #     max_cols=max_cols
    # )

    # Per-view summary
    # print(f"[view theta{th}_phi{ph}] Saved report: {fig_path}")
    per_object_rows = []
    for i, (fp, pct) in enumerate(zip(files, occlusion_pct), start=1):
        base = os.path.basename(fp)
        m = OBJ_RE.match(base)
        obj_id = int(m.group(3)) if m else None
        # print(f"  [{i:02d}] {base}  occlusion={pct:6.2f}%")
        per_object_rows.append({
            "level": "object",
            "theta": int(th),
            "phi": int(ph),
            "obj_id": obj_id,
            "filename": base,
            "occlusion_pct": round(pct, 6),
            "view_avg_pct": round(view_avg, 6),
            "view_std_pct": round(view_std, 6),
            "figure_path": fig_path
        })
    # print(f"  View average occlusion: {view_avg:.2f}%  std: {view_std:.2f}%\n")

    view_row = {
        "level": "view",
        "theta": int(th),
        "phi": int(ph),
        "obj_id": "",
        "filename": "",
        "occlusion_pct": "",
        "view_avg_pct": round(view_avg, 6),
        "view_std_pct": round(view_std, 6),
        "figure_path": fig_path
    }

    return occlusion_pct, view_avg, view_std, len(occlusion_pct), fig_path, per_object_rows, view_row







def main():
    
    # Fake identifiers (only used for filenames / logging)
    view_key = ("41", "0")   # theta, phi (strings expected downstream)

    # process_view expects [(obj_id, path), ...]
    obj_list = [
        (2, PATH_TO_OBJ),
    ]

    # Output directory (can be dummy)
    out_dir = "./_debug_out"
    os.makedirs(out_dir, exist_ok=True)

    # Parameters
    threshold = 0
    dpi = 100
    max_cols = 4

    # --- run ---
    (
        occlusion_pct,
        view_avg,
        view_std,
        num_objects,
        fig_path,
        per_object_rows,
        view_row
    ) = process_view(
        view_key=view_key,
        obj_list=obj_list,
        scene_path=PATH_TO_SCENE,
        threshold=threshold,
        out_dir=out_dir,
        dpi=dpi,
        max_cols=max_cols
    )

    # --- inspect ---
    print("Occlusion percentages:", occlusion_pct)
    print("View average:", view_avg)
    print("View std:", view_std)
    print("Num objects:", num_objects)


    # for view_key in sorted(objects_by_view.keys(), key=view_sort_key):
    #     obj_list = objects_by_view[view_key]  # [(obj_id, path), ...] bottom->top
    #     scene_path = scenes[view_key]
    #     pcts, view_avg, view_std, n, fig_path, per_object_rows, view_row = process_view(
    #         view_key, obj_list, scene_path, threshold, out_dir, args.dpi, args.max_cols
    #     )

    #     # Record view summary
    #     th, ph = view_key
    #     view_name = f"theta{th}_phi{ph}"
    #     view_summaries.append((view_name, view_avg, view_std))

    #     # *** ADDED: extend global per-object rows
    #     all_per_object_rows.extend(per_object_rows)

    #     all_pcts.extend(pcts)
    #     total_objs += n




# benchmarking:
import time

def benchmark():

    # benchmark vars
    n_iters = 1000

    t0 = time.perf_counter()

    # Fake identifiers (only used for filenames / logging)
    view_key = ("41", "0")   # theta, phi (strings expected downstream)

    # process_view expects [(obj_id, path), ...]
    obj_list = [
        (2, PATH_TO_OBJ),
    ]

    # Output directory (can be dummy)
    out_dir = "./_debug_out"
    # os.makedirs(out_dir, exist_ok=True)

    # Parameters
    threshold = 0
    dpi = 100
    max_cols = 4

    for _ in range(n_iters):
        process_view(
            view_key=view_key,
            obj_list=obj_list,
            scene_path=PATH_TO_SCENE,
            threshold=threshold,
            out_dir=out_dir,
            dpi=dpi,
            max_cols=max_cols
        )
    t1 = time.perf_counter()
    print(f"Avg time per run: {(t1 - t0)/n_iters:.6f}s")
    print(f"total time: {t1 - t0}")





if __name__ == "__main__":
    main()
    benchmark()





