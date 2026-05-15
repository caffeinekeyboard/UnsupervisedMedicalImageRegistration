import torch
import torch.nn as nn
import torch.nn.functional as F


class GumNetSpatialAlignment(nn.Module):
    """
    Full 2D Affine (6-parameter) Transformation Regression and Spatial Warping Module
    for the GumNet architecture.

    Unlike `GumNetRigidAlignment` (which only allows rotation + translation), this head
    predicts the full 2x3 affine matrix and can therefore represent scaling and shearing
    in addition to rotation and translation.

    The 6 outputs of the regression head are interpreted as an *additive offset from the
    identity matrix*. With the final FC initialized to zero (weight and bias), the offset
    starts at zero and the network outputs the identity transform at the first step. This
    parametrization avoids any need for sigmoid-bounding while still giving a clean
    identity initialization.

    Args:
        input_dim (int, optional): Total number of features after concatenating both
            bidirectional correlation vectors. Defaults to 8192 (two 4096-dim vectors).

    Shape:
        - Input 1 (c_ab): `(B, D)` correlation vector A->B.
        - Input 2 (c_ba): `(B, D)` correlation vector B->A.
        - Input 3 (source_image): `(B, C, H, W)`.
        - Output 1 (warped_image): `(B, C, H, W)`.
        - Output 2 (affine_matrix): `(B, 2, 3)`.

    Architectural Flow & Tensor Dimensions:
        - Inputs:
            - c_ab:                 (B, 4096)
            - c_ba:                 (B, 4096)
            - source_image:         (B, C, 192, 192)
        - Concatenation:            (B, 8192)
        - Block 1 (Thinking):
            - Linear + ReLU:        (B, 2000)
        - Block 2 (Thinking):
            - Linear + ReLU:        (B, 2000)
        - Block 3 (Delta Predictor):
            - Linear (raw):         (B, 6)    | Additive offset from identity
        - Reshape:                  (B, 2, 3)
        - Affine Matrix:            (B, 2, 3) = identity + delta
        - Spatial Transformer:      (B, C, H, W) | Bilinear grid sampling

    Examples:
        >>> regressor = GumNetSpatialAlignment(input_dim=8192)
        >>> c_ab = torch.randn(8, 4096)
        >>> c_ba = torch.randn(8, 4096)
        >>> image = torch.randn(8, 1, 192, 192)
        >>> warped, affine_matrix = regressor(c_ab, c_ba, image)
        >>> warped.shape, affine_matrix.shape
        (torch.Size([8, 1, 192, 192]), torch.Size([8, 2, 3]))
    """
    def __init__(self, input_dim=8192):
        super(GumNetSpatialAlignment, self).__init__()

        self.fc1 = nn.Linear(input_dim, 2000)
        self.fc2 = nn.Linear(2000, 2000)
        self.fc_out = nn.Linear(2000, 6)

        # Zero-init the head so the predicted delta is 0 -> matrix = identity.
        self._initialize_identity()

        identity = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.register_buffer("identity_matrix", identity)

    def _initialize_identity(self):
        nn.init.zeros_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

    def forward(self, c_ab, c_ba, source_image):
        """
        Forward pass to predict the affine transformation and warp the source image.

        Args:
            c_ab (torch.Tensor): Correlation features from branch A to B, shape (B, 4096).
            c_ba (torch.Tensor): Correlation features from branch B to A, shape (B, 4096).
            source_image (torch.Tensor): The impression to be warped, shape (B, C, H, W).

        Returns:
            warped_image (torch.Tensor): The affinely aligned impression, shape (B, C, H, W).
            affine_matrix (torch.Tensor): The predicted 2x3 affine matrix, shape (B, 2, 3).
        """
        c = torch.cat([c_ab, c_ba], dim=1)
        c = F.relu(self.fc1(c))
        c = F.relu(self.fc2(c))

        delta = self.fc_out(c).view(-1, 2, 3)
        affine_matrix = self.identity_matrix.unsqueeze(0) + delta   # (B, 2, 3)

        grid = F.affine_grid(affine_matrix, source_image.size(), align_corners=False)
        warped_image = F.grid_sample(
            source_image,
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=False,
        )

        return warped_image, affine_matrix
