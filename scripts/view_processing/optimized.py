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

import cupy as cp
import numpy as np

OBJ_RE   = re.compile(r"^theta(\d+)_phi(\d+)_obj(\d+)_color\.png$")
SCENE_RE = re.compile(r"^theta(\d+)_phi(\d+)_scene\.png$")
PATH_TO_OBJ = "./png_out2/41_obj004.png"
PATH_TO_SCENE = "./png_out2/41_scene.png"

cuda_source = r'''
extern "C" __global__
void occlusion_kernel(
    const unsigned char* scene_rgb,
    const unsigned char* object_mask,
    const unsigned char* object_color,
    int H,
    int W,
    int* occluded_count,
    int* total_count
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pixels = H * W;
    if (idx >= num_pixels) return;

    if (object_mask[idx]) {
        atomicAdd(total_count, 1);
        int rgb_offset = idx * 3;
        bool matches =
            scene_rgb[rgb_offset + 0] == object_color[0] &&
            scene_rgb[rgb_offset + 1] == object_color[1] &&
            scene_rgb[rgb_offset + 2] == object_color[2];

        if (!matches) {
            atomicAdd(occluded_count, 1);
        }
    }
}
'''



def process_view(view_key, obj_list, scene_path, threshold, out_dir, dpi, max_cols):
    """
    takes SINGLE scene image and multiple isolated object images in the scene,
    converts both to tensor where for each pixel, there is an array for its rgb value

    ex:
        real image pixels: [red, blue, black ....]
        tensor should be: [[255 0 0], [0 0 255], [0 0 0] ....]
    -> (image) -> (H, W, 3)
    
    then compares 

    args:
        view_key:
        obj_list: stored as list of tuples like (object_id:int, path:string)
        scene_path:
        threshold: used for boolean mask that informs where on the image the object is located
                   used with the single object images, ASSUMES BACKGROUND IS SOLID COLOR, default black
        out_dir:
        dpi:
        max_cols:
    """

    # get all objects by iterating over 2nd value in obj_list tuples
    all_filepaths = [p for _, p in obj_list]

    # create (H, W, 3) tensor and boolean mask as the image data
    np_rgb_images = []
    obj_pixel_loc_masks = []
    # save the current objects color
    obj_colors = [] # 3 values, will be used for matching
    for filepath in all_filepaths:
        # image to rgb with PIL and numpy (from original implementation)
        np_rgb_image = np.asarray(Image.open(filepath).convert("RGB"))
        np_rgb_images.append(np_rgb_image)
        # print(np_rgb_image.shape)
        # generate mask, true only in locations where pixels are non-black (remember assuming black background)
        obj_pixels = (np_rgb_image > threshold).any(axis=2)
        obj_pixel_loc_masks.append(obj_pixels)
        # print(obj_pixels.shape)
        # find the first non-black pixel to save object color
        coords = np.argwhere(obj_pixels)
        if coords.size > 0:
            y, x = coords[0]
            obj_colors.append(np_rgb_image[y, x].astype(np.uint8))
            # print(f"object color is {np_rgb_image[y, x]}")
        else:
            # if object has no pixels, default to black
            obj_colors.append(np.array([0, 0, 0], dtype=np.uint8))
            print(f"no object visible in single object image {filepath}")


    # consistency check from original impl
    #   note, not using masks
    H, W, _ = np_rgb_images[0].shape
    for i, (rgb_tensor, pixel_mask) in enumerate(zip(np_rgb_images, obj_pixel_loc_masks)):
        if rgb_tensor.shape != (H, W, 3) or pixel_mask.shape != (H, W):
            raise ValueError(f"All images in view {view_key} must be same size. "
                             f"{all_filepaths[i]} has {rgb_tensor.shape}, mask {pixel_mask.shape}, expected {(H, W, 3)}")


    # get scene as rgb+numpy
    # TODO: repeated, should be function?
    scene_rgb_np = np.asarray(Image.open(scene_path).convert("RGB"))
    # check shape
    if scene_rgb_np.shape != (H, W, 3):
        raise ValueError(
            f"Scene image size mismatch for view {view_key}. "
            f"Scene {os.path.basename(scene_path)} has {scene_rgb_np.shape}, expected {(H, W, 3)}"
        )


    # calculation:
    kernel = cp.RawKernel(cuda_source, "occlusion_kernel")

    # TODO!! only meant for single object, must change to loop over all objects
    # must convert to cupy arrays
    # scene_gpu = cp.asarray(scene_rgb_np, dtype=cp.uint8)
    # mask_gpu = cp.asarray(np_rgb_images[0], dtype=cp.uint8)
    # color_gpu = cp.asarray(obj_colors[0], dtype=cp.uint8)

    # #
    # occluded_gpu = cp.zeros(1, dtype=cp.int32)
    # total_gpu = cp.zeros(1, dtype=cp.int32)


    scene_gpu = cp.asarray(scene_rgb_np.ravel(), dtype=cp.uint8)

    threads_per_block = 256
    num_pixels = H * W
    blocks = (num_pixels + threads_per_block - 1) // threads_per_block

    occlusion_pct = []

    for object_pixel_mask, object_color in zip(obj_pixel_loc_masks, obj_colors):

        mask_gpu = cp.asarray(object_pixel_mask.ravel(), dtype=cp.uint8)
        color_gpu = cp.asarray(object_color, dtype=cp.uint8)

        occluded_gpu = cp.zeros(1, dtype=cp.int32)
        total_gpu = cp.zeros(1, dtype=cp.int32)

        kernel(
            (blocks,),
            (threads_per_block,),
            (
                scene_gpu,
                mask_gpu,
                color_gpu,
                H,
                W,
                occluded_gpu,
                total_gpu,
            )
        )

        occluded_count = int(occluded_gpu.get()[0])
        total_count = int(total_gpu.get()[0])

        occlusion_percentage = (
            occluded_count / total_count * 100.0
            if total_count > 0 else 0.0
        )

        occlusion_pct.append(occlusion_percentage)

    # print(occluded)
    # print(total)
    # print(pct)




    # from orig impl., things for return:
    
    # Sanity warning: if an object's color never appears in the scene overlay, print a warning
    # for i, color in enumerate(obj_colors):
    #     if not np.any(np.all(scene_rgb == color, axis=2)):
    #         print(f"[warn] object file {os.path.basename(files[i])}: color {color.tolist()} not present in scene overlay — check naming/UID consistency.")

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
    for i, (fp, pct) in enumerate(zip(all_filepaths, occlusion_pct), start=1):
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
    # os.makedirs(out_dir, exist_ok=True)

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





