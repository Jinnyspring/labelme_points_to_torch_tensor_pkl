"""
LabelMe points convert → torch tensor → generate pkl file

Usage:
  python labelme_to_pkl.py --i roi_furnace1.json --out roi_furnace1.pkl
"""

import argparse
import json
import pickle
from pathlib import Path
import numpy as np
from typing import List

import cv2
import torch


class ConvertLabelmeToPkl:
    def get_points_from_labelme(
            self,
            labelme_path: Path,
            ) -> List[List[float]]:

        with labelme_path.open("r", encoding="utf-8") as f:
            labelme_data = json.load(f)

        roi_points = []
        for shape in labelme_data["shapes"]:
            roi_points.extend(shape["points"])

        return roi_points

    def convert_points_to_tensor(
            self,
            roi_points: List[List[float]],
            ) -> torch.tensor:

        roi_mask = np.zeros((2160, 3840), dtype=np.uint8)
        pts = np.array(roi_points, dtype=np.int32)
        cv2.fillPoly(roi_mask, [pts], color=1)

        roi_tensor = torch.from_numpy(roi_mask).float()
        roi_tensor = roi_tensor.unsqueeze(0)

        return roi_tensor

    def generate_pkl(
            self,
            pkl_path: Path,
            roi_tensor: torch.Tensor,
            ) -> None:

        with pkl_path.open("wb") as file:
            pickle.dump(roi_tensor, file)


    def parse_args(self) -> argparse.Namespace:
        parser = argparse.ArgumentParser(description="Convert labelMe points to pkl file.")
        parser.add_argument("-i", dest="json", help="labelme file path")
        parser.add_argument("-o", dest="out", help="save pkl file path (default: LABELMEFILENAME.pkl)")
        return parser.parse_args()


    def main(self) -> None:
        args = self.parse_args()

        labelme_path = Path(args.json)
        if args.out:
            pkl_path = Path(args.out)
        else:
            pkl_path = labelme_path.with_suffix(".pkl")

        roi_points = self.get_points_from_labelme(labelme_path) 
        roi_tensor = self.convert_points_to_tensor(roi_points)
        print("shape:", roi_tensor.shape)
        print("dtype:", roi_tensor.dtype)
        print("min/max:", roi_tensor.min().item(), roi_tensor.max().item())

        self.generate_pkl(pkl_path, roi_tensor)

        print(f"pkl file saved. :: {pkl_path}")

if __name__ == "__main__":
    convert_labelme_to_pkl = ConvertLabelmeToPkl()
    convert_labelme_to_pkl.main()

