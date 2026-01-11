import argparse
import pickle
import torch
import numpy as np
import matplotlib.pyplot as plt


def load_tensor_from_pkl(pkl_path: str) -> torch.Tensor:
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    if not isinstance(data, torch.Tensor):
        raise TypeError(f"PKL does not contain torch.Tensor (got {type(data)})")

    return data


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    # cpu / detach
    tensor = tensor.detach().cpu()

    # (C,H,W) -> (H,W,C)
    if tensor.ndim == 3 and tensor.shape[0] in (1, 3):
        tensor = tensor.permute(1, 2, 0)

    return tensor.numpy()


def show_image(img: np.ndarray):
    plt.figure(figsize=(8, 8))

    if img.ndim == 2 or (img.ndim == 3 and img.shape[-1] == 1):
        plt.imshow(img.squeeze(), cmap="gray")
    else:
        plt.imshow(img)

    plt.axis("off")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Show torch.Tensor image from pkl")
    parser.add_argument(
        "-i", "--input",
        required=True,
        help="Path to pkl file containing torch.Tensor"
    )

    args = parser.parse_args()

    tensor = load_tensor_from_pkl(args.input)
    print("Tensor shape:", tuple(tensor.shape))
    print("Tensor dtype:", tensor.dtype)
    print("min/max:", tensor.min().item(), tensor.max().item())

    img = tensor_to_image(tensor)
    show_image(img)


if __name__ == "__main__":
    main()
