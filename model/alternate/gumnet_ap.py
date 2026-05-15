import torch.nn as nn
from model.alternate.gumnet_feature_extraction_ap import GumNetFeatureExtractionAP
from model.gumnet_siamese_matching import GumNetSiameseMatching
from model.gumnet_non_linear_alignment import GumNetNonLinearAlignment
from model.gumnet_rigid_alignment import GumNetRigidAlignment
from model.gumnet_spatial_alignment import GumNetSpatialAlignment


_VALID_ALIGNMENTS = {"non_linear", "rigid", "affine"}


class GumNet(nn.Module):
    """
    GumNet Average Pooling variant with a selectable spatial-alignment head.

    Args:
        in_channels (int, optional): Number of input channels for images. Defaults to 1.
        grid_size (int, optional): Control-point grid size for the non-linear head.
            Ignored for `rigid` and `affine`. Defaults to 4.
        alignment (str, optional): Which alignment head to use — one of
            {'non_linear', 'rigid', 'affine'}. Defaults to 'non_linear'.

    Shape: see `model/gumnet.py::GumNet`.
    """

    def __init__(self, in_channels=1, grid_size=4, alignment="non_linear"):
        super(GumNet, self).__init__()
        if alignment not in _VALID_ALIGNMENTS:
            raise ValueError(
                f"alignment must be one of {sorted(_VALID_ALIGNMENTS)}; got {alignment!r}"
            )

        self.feature_extractor = GumNetFeatureExtractionAP(in_channels=in_channels)
        self.siamese_matcher = GumNetSiameseMatching()
        self.alignment = alignment
        self.spatial_aligner = _build_aligner(alignment, grid_size)

    def forward(self, template, impression):
        template_features = self.feature_extractor(template, branch='Sa')
        impression_features = self.feature_extractor(impression, branch='Sb')
        corr_ab, corr_ba = self.siamese_matcher(template_features, impression_features)
        warped_impression, transform_params = self.spatial_aligner(corr_ab, corr_ba, impression)
        return warped_impression, transform_params


def _build_aligner(alignment: str, grid_size: int) -> nn.Module:
    if alignment == "non_linear":
        return GumNetNonLinearAlignment(grid_size=grid_size)
    if alignment == "rigid":
        return GumNetRigidAlignment()
    if alignment == "affine":
        return GumNetSpatialAlignment()
    raise ValueError(f"unknown alignment: {alignment!r}")
