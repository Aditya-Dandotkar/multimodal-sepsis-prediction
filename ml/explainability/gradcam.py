"""
Grad-CAM implementation for chest X-ray classification.

Supports:
    - DenseNet121 imaging classifiers
    - Frozen feature extraction backbones
    - Class-specific gradient extraction
    - Spatial activation heatmaps
    - Heatmap overlays
    - Explanation visualization
    - PNG and JSON export

Generated explanations are intended for research use.

Grad-CAM highlights model-sensitive spatial regions.
It does not provide clinical diagnosis or confirm
the location of disease.
"""

import json

from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np
import torch

from PIL import Image

from torch import nn
from torch.nn import functional as F

from ml.data.nih_dataset import (
    NIHChestXrayDataset,
)

from ml.preprocessing.image_preprocessing import (
    ImagePreprocessor,
    get_inference_transforms,
)


class GradCAMExplainer:
    """
    Gradient-weighted Class Activation Mapping.

    Compatible with:
        - ChestXrayCNN
        - ImagingClassifier

    Default target:
        Final DenseNet121 normalization layer.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
        class_names: Optional[Sequence[str]] = None,
        image_size: int = 224,
        device=None,
    ):

        if not isinstance(model, nn.Module):

            raise TypeError(
                "Expected a PyTorch neural network."
            )

        if (
            not isinstance(image_size, int)
            or image_size <= 0
        ):

            raise ValueError(
                "Image size must be positive."
            )

        self.device = torch.device(
            device
            if device is not None
            else (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        )

        self.model = model.to(self.device)

        self.image_size = image_size

        self.preprocessor = get_inference_transforms(
            image_size=image_size
        )

        if class_names is None:

            class_names = (
                NIHChestXrayDataset.DISEASES
            )

        self.class_names = list(class_names)

        if not self.class_names:

            raise ValueError(
                "At least one class name is required."
            )

        if len(self.class_names) != len(
            set(self.class_names)
        ):

            raise ValueError(
                "Duplicate disease class names."
            )

        if target_layer is None:

            self.target_layer = (
                self._resolve_target_layer()
            )

        else:

            self.target_layer = target_layer

        if not isinstance(
            self.target_layer,
            nn.Module,
        ):

            raise TypeError(
                "Target layer must be a PyTorch module."
            )

        if not any(
            module is self.target_layer
            for module in self.model.modules()
        ):

            raise ValueError(
                "Target layer does not belong to the model."
            )

    def _resolve_target_layer(self):
        """
        Identify the appropriate spatial feature layer.
        """

        if hasattr(
            self.model,
            "get_gradcam_target_layer",
        ):

            return (
                self.model.get_gradcam_target_layer()
            )

        if hasattr(self.model, "encoder"):

            encoder = self.model.encoder

            if hasattr(
                encoder,
                "get_gradcam_target_layer",
            ):

                return (
                    encoder.get_gradcam_target_layer()
                )

        if hasattr(self.model, "features"):

            features = self.model.features

            if hasattr(features, "norm5"):

                return features.norm5

        raise ValueError(
            "Unable to automatically determine "
            "the Grad-CAM target layer."
        )

    def resolve_class_index(
        self,
        target_class: Union[str, int],
    ) -> int:
        """
        Resolve a disease name or numerical index.
        """

        if isinstance(target_class, str):

            lookup = {
                name.lower(): index

                for index, name in enumerate(
                    self.class_names
                )
            }

            key = target_class.strip().lower()

            if key not in lookup:

                raise ValueError(
                    f"Unknown target class: {target_class}"
                )

            return lookup[key]

        if (
            isinstance(target_class, int)
            and not isinstance(target_class, bool)
        ):

            if not (
                0 <= target_class < len(self.class_names)
            ):

                raise ValueError(
                    "Target class index is out of range."
                )

            return target_class

        raise TypeError(
            "Target class must be a name or integer."
        )

    def preprocess_image(
        self,
        image: Union[str, Path, Image.Image],
    ) -> torch.Tensor:
        """
        Prepare a chest X-ray for explanation.
        """

        if isinstance(image, (str, Path)):

            tensor = (
                self.preprocessor.preprocess_image(
                    image
                )
            )

        elif isinstance(image, Image.Image):

            tensor = self.preprocessor(
                image
            )

        else:

            raise TypeError(
                "Expected a PIL image or image path."
            )

        return tensor.unsqueeze(0).to(
            self.device
        )

    def _validate_input(
        self,
        image_tensor: torch.Tensor,
    ):
        """
        Validate a single normalized image.
        """

        if not isinstance(
            image_tensor,
            torch.Tensor,
        ):

            raise TypeError(
                "Expected a PyTorch tensor."
            )

        if image_tensor.ndim != 4:

            raise ValueError(
                "Expected shape (1, 3, height, width)."
            )

        if image_tensor.shape[0] != 1:

            raise ValueError(
                "Grad-CAM requires one image at a time."
            )

        if image_tensor.shape[1] != 3:

            raise ValueError(
                "Expected three image channels."
            )

        if tuple(image_tensor.shape[2:]) != (
            self.image_size,
            self.image_size,
        ):

            raise ValueError(
                "Unexpected image dimensions."
            )

        if not image_tensor.is_floating_point():

            raise TypeError(
                "Image tensor must be floating point."
            )

        if not torch.isfinite(
            image_tensor
        ).all().item():

            raise ValueError(
                "Image tensor contains invalid values."
            )

    @staticmethod
    def normalize_heatmap(
        heatmap: torch.Tensor,
    ) -> torch.Tensor:
        """
        Normalize a heatmap into the range [0, 1].

        A constant activation map is returned as zeros.
        """

        if heatmap.ndim != 2:

            raise ValueError(
                "Heatmap must be two-dimensional."
            )

        if not torch.isfinite(heatmap).all().item():

            raise ValueError(
                "Heatmap contains invalid values."
            )

        minimum = heatmap.min()

        maximum = heatmap.max()

        difference = maximum - minimum

        if difference.item() <= 1e-12:

            return torch.zeros_like(
                heatmap
            )

        normalized = (
            heatmap - minimum
        ) / difference

        return normalized.clamp(
            0.0,
            1.0,
        )

    def generate(
        self,
        image_tensor: torch.Tensor,
        target_class: Union[str, int],
    ) -> dict:
        """
        Generate a class-specific Grad-CAM heatmap.

        Gradients are computed from the selected raw
        output logit with respect to spatial activations.

        The input requires gradients so that Grad-CAM
        remains functional with frozen CNN parameters.
        """

        self._validate_input(
            image_tensor
        )

        class_index = self.resolve_class_index(
            target_class
        )

        activations = []

        previous_mode = self.model.training

        def capture_activation(
            module,
            inputs,
            output,
        ):

            if not isinstance(output, torch.Tensor):

                raise TypeError(
                    "Target layer must produce a tensor."
                )

            activations.append(output)

        hook = self.target_layer.register_forward_hook(
            capture_activation
        )

        self.model.eval()

        try:

            with torch.inference_mode(False):

                with torch.enable_grad():

                    image_input = (
                        image_tensor.detach()
                        .clone()
                        .to(
                            device=self.device,
                            dtype=torch.float32,
                        )
                        .requires_grad_(True)
                    )

                    logits = self.model(
                        image_input
                    )

                    if not isinstance(
                        logits,
                        torch.Tensor,
                    ):

                        raise TypeError(
                            "Model must return raw logits."
                        )

                    if logits.ndim != 2:

                        raise ValueError(
                            "Expected classification logits "
                            "with shape (1, classes)."
                        )

                    if logits.shape != (
                        1,
                        len(self.class_names),
                    ):

                        raise ValueError(
                            "Model output does not match "
                            "the supplied class names."
                        )

                    if not torch.isfinite(
                        logits
                    ).all().item():

                        raise RuntimeError(
                            "Model generated invalid logits."
                        )

                    if len(activations) != 1:

                        raise RuntimeError(
                            "Expected exactly one target "
                            "layer activation."
                        )

                    activation = activations[0]

                    if activation.ndim != 4:

                        raise RuntimeError(
                            "Grad-CAM requires spatial "
                            "feature maps."
                        )

                    if not activation.requires_grad:

                        raise RuntimeError(
                            "Target activations do not "
                            "support gradient calculation."
                        )

                    target_score = logits[
                        0,
                        class_index,
                    ]

                    gradients = torch.autograd.grad(
                        outputs=target_score,

                        inputs=activation,

                        retain_graph=False,

                        create_graph=False,
                    )[0]

                    if not torch.isfinite(
                        gradients
                    ).all().item():

                        raise RuntimeError(
                            "Invalid activation gradients."
                        )

                    weights = gradients.mean(
                        dim=(2, 3),
                        keepdim=True,
                    )

                    weighted_features = (
                        weights * activation
                    )

                    raw_heatmap = weighted_features.sum(
                        dim=1,
                        keepdim=True,
                    )

                    positive_heatmap = F.relu(
                        raw_heatmap
                    )

                    resized = F.interpolate(
                        positive_heatmap,

                        size=image_input.shape[2:],

                        mode="bilinear",

                        align_corners=False,
                    )

                    heatmap = self.normalize_heatmap(
                        resized[0, 0]
                    )

                    probability = torch.sigmoid(
                        target_score
                    )

                    heatmap_array = (
                        heatmap.detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )

                    return {
                        "target_class": (
                            self.class_names[class_index]
                        ),

                        "class_index": class_index,

                        "logit": float(
                            target_score.detach()
                            .cpu()
                            .item()
                        ),

                        "model_score": float(
                            probability.detach()
                            .cpu()
                            .item()
                        ),

                        "activation_shape": list(
                            activation.shape
                        ),

                        "gradient_shape": list(
                            gradients.shape
                        ),

                        "heatmap": heatmap_array,

                        "heatmap_shape": list(
                            heatmap_array.shape
                        ),

                        "has_positive_activation": bool(
                            np.max(heatmap_array) > 0
                        ),
                    }

        finally:

            hook.remove()

            activations.clear()

            self.model.train(
                previous_mode
            )

    def explain_image(
        self,
        image: Union[str, Path, Image.Image],
        target_class: Union[str, int],
    ) -> dict:
        """
        Preprocess and explain a chest X-ray.
        """

        image_tensor = self.preprocess_image(
            image
        )

        return self.generate(
            image_tensor,
            target_class,
        )

    @staticmethod
    def restore_image(
        image_tensor: torch.Tensor,
    ) -> np.ndarray:
        """
        Reverse ImageNet normalization.

        Returns an RGB image in the range [0, 1].
        """

        if image_tensor.ndim == 4:

            if image_tensor.shape[0] != 1:

                raise ValueError(
                    "Expected one image."
                )

            image_tensor = image_tensor[0]

        if (
            image_tensor.ndim != 3
            or image_tensor.shape[0] != 3
        ):

            raise ValueError(
                "Expected a three-channel image tensor."
            )

        restored = ImagePreprocessor.denormalize(
            image_tensor.detach().cpu()
        )

        return (
            restored.permute(1, 2, 0)
            .numpy()
            .astype(np.float32)
        )

    @staticmethod
    def create_overlay(
        original_image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4,
        colormap: str = "jet",
    ) -> np.ndarray:
        """
        Overlay a Grad-CAM heatmap on the
        preprocessed chest X-ray.
        """

        if not 0.0 <= alpha <= 1.0:

            raise ValueError(
                "Alpha must be between 0 and 1."
            )

        original_image = np.asarray(
            original_image,
            dtype=np.float32,
        )

        heatmap = np.asarray(
            heatmap,
            dtype=np.float32,
        )

        if (
            original_image.ndim != 3
            or original_image.shape[2] != 3
        ):

            raise ValueError(
                "Expected an RGB image."
            )

        if heatmap.ndim != 2:

            raise ValueError(
                "Expected a two-dimensional heatmap."
            )

        if original_image.shape[:2] != heatmap.shape:

            raise ValueError(
                "Image and heatmap dimensions differ."
            )

        if not np.isfinite(original_image).all():

            raise ValueError(
                "Original image contains invalid values."
            )

        if not np.isfinite(heatmap).all():

            raise ValueError(
                "Heatmap contains invalid values."
            )

        if (
            heatmap.min() < 0
            or heatmap.max() > 1
        ):

            raise ValueError(
                "Heatmap must be normalized."
            )

        if heatmap.max() <= 0:

            return original_image.copy()

        color_map = plt.get_cmap(
            colormap
        )

        colored_heatmap = color_map(
            heatmap
        )[:, :, :3]

        opacity = (
            alpha * heatmap[:, :, None]
        )

        overlay = (
            (1.0 - opacity) * original_image
            + opacity * colored_heatmap
        )

        return np.clip(
            overlay,
            0.0,
            1.0,
        ).astype(np.float32)

    def visualize(
        self,
        image_tensor: torch.Tensor,
        explanation: dict,
        output_path: Union[str, Path],
        development: bool = True,
    ):
        """
        Save a three-panel Grad-CAM figure.

        Panels:
            - Original preprocessed X-ray
            - Grad-CAM heatmap
            - Heatmap overlay
        """

        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        original = self.restore_image(
            image_tensor
        )

        heatmap = explanation["heatmap"]

        overlay = self.create_overlay(
            original,
            heatmap,
        )

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(15, 5),
        )

        axes[0].imshow(original)

        axes[0].set_title(
            "Input Chest X-ray"
        )

        heatmap_plot = axes[1].imshow(
            heatmap,

            cmap="jet",

            vmin=0,

            vmax=1,
        )

        axes[1].set_title(
            "Grad-CAM Activation"
        )

        axes[2].imshow(
            overlay
        )

        axes[2].set_title(
            "Activation Overlay"
        )

        for axis in axes:

            axis.axis("off")

        target = explanation[
            "target_class"
        ]

        title = (
            f"Grad-CAM Explanation: {target}"
        )

        if development:

            title += (
                "\nDevelopment model — "
                "not clinically validated"
            )

        fig.suptitle(
            title,

            fontsize=14,

            fontweight="bold",
        )

        fig.colorbar(
            heatmap_plot,

            ax=axes[1],

            fraction=0.046,

            pad=0.04,
        )

        if not explanation["has_positive_activation"]:

            fig.text(
                0.5,

                0.02,

                "No positive spatial activation detected.",

                ha="center",

                fontsize=10,
            )

        fig.subplots_adjust(
            top=0.78,
            bottom=0.1,
            wspace=0.15,
        )

        fig.savefig(
            output_path,

            dpi=300,

            bbox_inches="tight",
        )

        plt.close(fig)

        return output_path

    def export_explanation(
        self,
        image_tensor: torch.Tensor,
        explanation: dict,
        output_dir: Union[str, Path],
        development: bool = True,
    ):
        """
        Export a heatmap, overlay, visualization
        and explanation metadata.
        """

        output_dir = Path(
            output_dir
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        original = self.restore_image(
            image_tensor
        )

        heatmap = explanation["heatmap"]

        overlay = self.create_overlay(
            original,
            heatmap,
        )

        heatmap_path = (
            output_dir / "heatmap.png"
        )

        overlay_path = (
            output_dir / "overlay.png"
        )

        figure_path = (
            output_dir / "gradcam_explanation.png"
        )

        metadata_path = (
            output_dir / "explanation_metadata.json"
        )

        heatmap_image = Image.fromarray(
            np.round(
                heatmap * 255
            ).astype(np.uint8)
        )

        heatmap_image.save(
            heatmap_path
        )

        overlay_image = Image.fromarray(
            np.round(
                overlay * 255
            ).astype(np.uint8)
        )

        overlay_image.save(
            overlay_path
        )

        self.visualize(
            image_tensor=image_tensor,

            explanation=explanation,

            output_path=figure_path,

            development=development,
        )

        metadata = {
            key: value

            for key, value in explanation.items()

            if key != "heatmap"
        }

        metadata["method"] = "Grad-CAM"

        metadata["development_model"] = (
            development
        )

        metadata["clinical_interpretation"] = False

        metadata["description"] = (
            "Relative positive activation for the "
            "selected model output."
        )

        with metadata_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                metadata,

                file,

                indent=4,

                allow_nan=False,
            )

        return {
            "heatmap": heatmap_path,

            "overlay": overlay_path,

            "figure": figure_path,

            "metadata": metadata_path,
        }