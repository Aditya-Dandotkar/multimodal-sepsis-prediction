"""
Image preprocessing utilities for chest X-ray classification.

Supports NIH ChestX-ray14 and future compatible image datasets.
"""

from pathlib import Path
from typing import Union

import torch
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode


class ImagePreprocessor:
    """
    Prepares chest X-ray images for CNN-based feature extraction.

    Includes:
        - RGB conversion
        - Aspect-ratio-preserving resizing
        - Padding
        - Optional training augmentation
        - Tensor conversion
        - ImageNet normalization
    """

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        image_size: int = 224,
        augment: bool = False,
    ):
        if not isinstance(image_size, int) or image_size <= 0:
            raise ValueError(
                "Image size must be a positive integer."
            )

        self.image_size = image_size
        self.augment = augment

        self.transform = self._build_transform()

    def _build_transform(self):
        """
        Build the image transformation pipeline.
        """

        operations = [
            transforms.Lambda(self._convert_rgb),
            transforms.Lambda(self._resize_and_pad),
        ]

        if self.augment:
            operations.extend(
                [
                    transforms.RandomRotation(
                        degrees=5,
                        interpolation=InterpolationMode.BILINEAR,
                        fill=0,
                    ),
                    transforms.ColorJitter(
                        brightness=0.05,
                        contrast=0.05,
                    ),
                ]
            )

        operations.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=self.IMAGENET_MEAN,
                    std=self.IMAGENET_STD,
                ),
            ]
        )

        return transforms.Compose(operations)

    @staticmethod
    def _convert_rgb(image: Image.Image) -> Image.Image:
        """
        Convert grayscale or other PIL images to RGB.
        """

        if not isinstance(image, Image.Image):
            raise TypeError(
                "Expected a PIL image."
            )

        return image.convert("RGB")

    def _resize_and_pad(
        self,
        image: Image.Image,
    ) -> Image.Image:
        """
        Resize without stretching the original image.
        """

        return ImageOps.pad(
            image,
            (self.image_size, self.image_size),
            method=Image.Resampling.BILINEAR,
            color=(0, 0, 0),
            centering=(0.5, 0.5),
        )

    def __call__(
        self,
        image: Image.Image,
    ) -> torch.Tensor:
        """
        Apply preprocessing to a PIL image.
        """

        tensor = self.transform(image)

        self.validate_tensor(tensor)

        return tensor

    def preprocess_image(
        self,
        image_path: Union[str, Path],
    ) -> torch.Tensor:
        """
        Load and preprocess an image from disk.
        """

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        with Image.open(image_path) as image:
            return self(image)

    def prepare_inference(
        self,
        image_path: Union[str, Path],
    ) -> torch.Tensor:
        """
        Prepare a single image for model inference.

        Returns:
            Tensor of shape (1, 3, H, W).
        """

        if self.augment:
            raise ValueError(
                "Inference requires augmentation to be disabled."
            )

        tensor = self.preprocess_image(image_path)

        return tensor.unsqueeze(0)

    def validate_tensor(
        self,
        tensor: torch.Tensor,
    ) -> None:
        """
        Validate tensor shape, type and numerical values.
        """

        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                "Expected a PyTorch tensor."
            )

        expected_shape = (
            3,
            self.image_size,
            self.image_size,
        )

        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"Expected {expected_shape}, "
                f"received {tuple(tensor.shape)}"
            )

        if tensor.dtype != torch.float32:
            raise TypeError(
                "Expected float32 tensor."
            )

        if not torch.isfinite(tensor).all().item():
            raise ValueError(
                "Image tensor contains NaN or infinite values."
            )

    @classmethod
    def denormalize(
        cls,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        """
        Reverse ImageNet normalization for visualization.

        Useful for displaying Grad-CAM heatmaps.
        """

        if tensor.ndim not in (3, 4):
            raise ValueError(
                "Expected CHW or BCHW tensor."
            )

        if tensor.shape[-3] != 3:
            raise ValueError(
                "Expected three image channels."
            )

        if not tensor.is_floating_point():
            raise TypeError(
                "Expected a floating-point tensor."
            )

        mean = tensor.new_tensor(
            cls.IMAGENET_MEAN
        ).view(3, 1, 1)

        std = tensor.new_tensor(
            cls.IMAGENET_STD
        ).view(3, 1, 1)

        restored = tensor * std + mean

        return restored.clamp(0.0, 1.0)


def get_train_transforms(
    image_size: int = 224,
) -> ImagePreprocessor:
    """
    Preprocessing with mild training augmentation.
    """

    return ImagePreprocessor(
        image_size=image_size,
        augment=True,
    )


def get_validation_transforms(
    image_size: int = 224,
) -> ImagePreprocessor:
    """
    Deterministic validation preprocessing.
    """

    return ImagePreprocessor(
        image_size=image_size,
        augment=False,
    )


def get_test_transforms(
    image_size: int = 224,
) -> ImagePreprocessor:
    """
    Deterministic testing preprocessing.
    """

    return ImagePreprocessor(
        image_size=image_size,
        augment=False,
    )


def get_inference_transforms(
    image_size: int = 224,
) -> ImagePreprocessor:
    """
    Deterministic preprocessing for inference.
    """

    return ImagePreprocessor(
        image_size=image_size,
        augment=False,
    )