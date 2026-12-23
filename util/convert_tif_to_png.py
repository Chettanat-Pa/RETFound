"""
Generate .png images based on healthy or pathological lists.
"""
import itertools
import os
import sys
sys.path.insert(0, os.path.abspath(""))
import traceback

import numpy as np
import pandas as pd
from PIL import Image
from tifffile import imread
from tqdm import tqdm


def save_bscans_png(rawData_folders, excel_path, int_tags, save_folder_path):
    """
    :rawData_folder: folder containing OCT_Intensity.tiff files
    :excel_path: .xlsx file containing ID, B-scan start, and B-scan end
    :int_tags: Intensity tags
    :save_folder: Path to saved to
    """
    data_frame = pd.read_excel(excel_path)  # https://pandas.pydata.org/docs/reference/api/pandas.read_excel.html
    required_columns = {"Measurement ID", "B-scan start", "B-scan end"}
    # print(data_frame.columns )      # Index(['Measurement ID', 'B-scan start', 'B-scan end'], dtype='str')
    # print(set(data_frame.columns )) # {'B-scan end', 'Measurement ID', 'B-scan start'}
    if required_columns != set(data_frame.columns):
        raise ValueError("Incorrect excel columns")

    bscans = []
    gids = []
    bscan_ids = []

    for _, row in tqdm(data_frame.iterrows(), total=len(data_frame)):
        gid = str(row["Measurement ID"]).strip().strip('"')
        bscan_start = int(row["B-scan start"])
        bscan_end = int(row["B-scan end"])

        try:
            OCT_data = None
            for int_tag in int_tags:
                filename = gid + int_tag + ".tif"   # PN_000__20200528_010 + _OCTIntSES_view + .tif
                found = False
                for folder in rawData_folders:
                    for root, _, filenames in os.walk(folder):      # dirpath, dirnames, filenames
                        if filename in filenames:
                            OCT_data = imread(os.path.join(root, filename)).astype(np.float32)  # (bscan, vertical, horizontal)
                            OCT_path = os.path.join(save_folder_path, filename)
                            found = True
                            break
                    if found:
                        break
                if found:
                    break

            if OCT_data is None:
                raise FileNotFoundError("No OCTIntSES_view.tif found for {}".format(gid))
            if bscan_start < 1 or bscan_end < bscan_start:
                raise ValueError("Invalid B-scan range {}-{}".format(bscan_start, bscan_end))

            for bscan_id in range(bscan_start - 1, bscan_end):
                bscan = OCT_data[bscan_id]
                if np.isfinite(bscan).all():
                    bscans.append(bscan[None, ...])
                    gids.append(gid)
                    bscan_ids.append(bscan_id + 1)
                    
                    OCT_png_path = os.path.splitext(OCT_path)[0] + f"_{bscan_id+1}.png"
                    try:
                        bscan_image = Image.fromarray(bscan.astype(np.uint8))
                        bscan_image.save(OCT_png_path)
                    except:
                        print("Can't save {}".format(OCT_path))

            print(gid, " is done.")

        except Exception:
            print(gid, " has failed.")
            traceback.print_exc()   # print exceptional

    print("The number of B-scans is: ", len(bscans))
    print("The number of id is: ", len(gids))
    print("The number of unique id is: ", len(set(gids)))    # list allowed duplicated value, but set doesn't allowed duplicated values.
    
    return gids, bscan_ids


# %%
if __name__ == "__main__":
    # Healthy eyes XXX
    rawData_folder_paths = [r"E:\original dataset\Rahul 1\SynDOPU_Standard_Dataset", r"E:\original dataset\PAF Tiff 05\Tiff"]
    excel_path = r"D:\git_cog\pix2pix-DOPU\classifier\classifier_make_dataset\test_lists\healthy_PDOCT_1677bscans_test.xlsx"
    saved_folder = f"healthy_PDOCT_1677bscans_OCTIntSES_view_dataset"
    
    # Pathological eyes XXX
    # rawData_folder_paths = [r"E:\original dataset\Rahul 1\SynDOPU_Standard_Dataset", r"E:\original dataset\PAF Tiff 05\Tiff"]
    # excel_path = r"D:\git_cog\pix2pix-DOPU\classifier\classifier_make_dataset\test_lists\pathological_PDOCT_330bscans_test.xlsx"
    # saved_folder = f"pathological_PDOCT_330bscans_OCTIntSES_view_dataset"
    
    int_tags = ["_OCTIntSES_view", "_OCT_GlobComp_view"]
    
    # Make saved folder
    datasets_saved_path = r"D:\git\RETFound\datasets"
    saved_folder_path = os.path.join(datasets_saved_path, saved_folder)
    if os.path.exists(saved_folder_path):
        name = saved_folder
        for i in itertools.count(1):
            saved_folder = "{0}{1:01d}".format(name, i)
            saved_folder_path = os.path.join(datasets_saved_path, saved_folder)
            if not os.path.exists(saved_folder_path):
                break
    os.makedirs(saved_folder_path)
    
    # Process and save from .tif to .png
    gids, bscan_ids = save_bscans_png(rawData_folder_paths, excel_path, int_tags, saved_folder_path)
    gids = np.asarray(gids)
    bscan_ids = np.asarray(bscan_ids, dtype=np.int64)
    
    with open(os.path.join(saved_folder_path, "used_sample_ID.txt"), mode="w", encoding="utf-8") as f:
        f.writelines("\n".join(sorted(set(gids))))

    print("Saved to: ", saved_folder_path)