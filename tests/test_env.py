"""Smoke test: the core packages import and a multispectral ViT builds."""


def test_imports():
    import eo_pca_mae  # noqa: F401
    import lightning  # noqa: F401
    import pandas  # noqa: F401
    import rasterio  # noqa: F401
    import sklearn  # noqa: F401
    import terratorch  # noqa: F401
    import torchgeo  # noqa: F401
    import torch  # noqa: F401


def test_multispectral_vit():
    import timm
    import torch

    m = timm.create_model("vit_tiny_patch16_224", pretrained=False, in_chans=12, num_classes=0)
    assert m(torch.zeros(1, 12, 224, 224)).shape == (1, 192)
