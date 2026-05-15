import torch.nn as nn
from model.gumnet_feature_extraction import GumNetFeatureExtraction
from model.gumnet_siamese_matching import GumNetSiameseMatching
from model.gumnet_non_linear_alignment import GumNetNonLinearAlignment
from model.gumnet_rigid_alignment import GumNetRigidAlignment
from model.gumnet_spatial_alignment import GumNetSpatialAlignment


_VALID_ALIGNMENTS = {"non_linear", "rigid", "affine"}


class GumNet(nn.Module):
    """
    Complete GumNet architecture (DCT-pooling feature extractor) with a selectable
    spatial-alignment head.

    Args:
        in_channels (int, optional): Number of input channels for images. Defaults to 1.
        grid_size (int, optional): Control-point grid size for the non-linear head.
            Ignored for `rigid` and `affine`. Defaults to 4.
        alignment (str, optional): Which alignment head to use. One of:
            - 'non_linear': `GumNetNonLinearAlignment` -> control-point grid (default).
            - 'rigid':      `GumNetRigidAlignment`     -> 2x3 rigid matrix (rot + trans).
            - 'affine':     `GumNetSpatialAlignment`   -> 2x3 full affine matrix.

    Shape:
        - Input template: `(B, in_channels, 192, 192)`
        - Input impression: `(B, in_channels, 192, 192)`
        - Output warped_impression: `(B, in_channels, 192, 192)`
        - Output transform_params, depending on `alignment`:
            - non_linear -> `(B, 2, grid_size, grid_size)` control points
            - rigid      -> `(B, 2, 3)` rigid affine matrix
            - affine     -> `(B, 2, 3)` full affine matrix

    Examples:
        >>> model = GumNet(alignment='non_linear')
        >>> template = torch.randn(4, 1, 192, 192)
        >>> impression = torch.randn(4, 1, 192, 192)
        >>> warped, control_points = model(template, impression)
        >>> warped.shape, control_points.shape
        (torch.Size([4, 1, 192, 192]), torch.Size([4, 2, 4, 4]))
    """

    def __init__(self, in_channels=1, grid_size=4, alignment="non_linear"):
        super(GumNet, self).__init__()
        if alignment not in _VALID_ALIGNMENTS:
            raise ValueError(
                f"alignment must be one of {sorted(_VALID_ALIGNMENTS)}; got {alignment!r}"
            )

        self.feature_extractor = GumNetFeatureExtraction(in_channels=in_channels)
        self.siamese_matcher = GumNetSiameseMatching()
        self.alignment = alignment
        self.spatial_aligner = _build_aligner(alignment, grid_size)

    def forward(self, template, impression):
        """
        Forward pass through the complete GumNet.

        Args:
            template (torch.Tensor): Template image, shape (B, C, 192, 192).
            impression (torch.Tensor): Impression image to align, shape (B, C, 192, 192).

        Returns:
            warped_impression (torch.Tensor): Aligned impression, shape (B, C, 192, 192).
            transform_params (torch.Tensor): Either a control-point grid
                `(B, 2, grid_size, grid_size)` or a 2x3 (rigid/affine) matrix `(B, 2, 3)`,
                depending on the configured alignment.
        """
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
