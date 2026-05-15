import torch
import torch.nn as nn
import torch.nn.functional as F


class GumNetRigidAlignment(nn.Module):
    """
    Rigid (rotation + translation) alignment head for the GumNet architecture.

    Predicts 3 parameters per pair — rotation angle theta and 2D translation
    (tx, ty) — and assembles the canonical 2x3 rigid affine matrix
        [[ cos(theta), -sin(theta), tx ],
         [ sin(theta),  cos(theta), ty ]].

    Args:
        input_dim (int, optional): Total number of features after concatenating
            both bidirectional correlation vectors. Defaults to 8192 (two
            4096-dim correlation vectors).

    Shape:
        - Input 1 (c_ab): `(B, D)` where `D` is the dimension of one correlation vector.
        - Input 2 (c_ba): `(B, D)` matching `c_ab`.
        - Input 3 (source_image): `(B, C, H, W)`.
        - Output 1 (warped_image): `(B, C, H, W)`.
        - Output 2 (rigid_matrix): `(B, 2, 3)`.

    Architectural Flow & Tensor Dimensions:
        - Inputs:
            - c_ab:                 (B, 4096)
            - c_ba:                 (B, 4096)
            - source_image:         (B, C, 192, 192)
        - Concatenation:            (B, 8192)  | torch.cat([c_ab, c_ba], dim=1)
        - Block 1 (Thinking):
            - Linear + ReLU:        (B, 2000)
        - Block 2 (Thinking):
            - Linear + ReLU:        (B, 2000)
        - Block 3 (Decision Maker):
            - Linear + Sigmoid:     (B, 3)     | Range: [0, 1]
        - Geometric Scaling:
            - Theta (Rotation):     [-pi, pi] radians
            - Tx, Ty (Translation): [-1.0, 1.0] normalized coordinates
        - Rigid Matrix Assembly:    (B, 2, 3)  | Identity at init (theta=tx=ty=0)
        - Spatial Transformer:      (B, C, H, W) | Bilinear grid sampling

    Examples:
        >>> regressor = GumNetRigidAlignment(input_dim=8192)
        >>> c_ab = torch.randn(8, 4096)
        >>> c_ba = torch.randn(8, 4096)
        >>> image = torch.randn(8, 1, 192, 192)
        >>> warped, rigid_matrix = regressor(c_ab, c_ba, image)
        >>> warped.shape, rigid_matrix.shape
        (torch.Size([8, 1, 192, 192]), torch.Size([8, 2, 3]))
    """
    def __init__(self, input_dim=8192):
        super(GumNetRigidAlignment, self).__init__()

        self.fc1 = nn.Linear(input_dim, 2000)
        self.fc2 = nn.Linear(2000, 2000)
        self.fc_out = nn.Linear(2000, 3)

        # Zero-init weight + bias so sigmoid(0) = 0.5 -> (theta, tx, ty) = (0, 0, 0).
        self._initialize_identity()

    def _initialize_identity(self):
        nn.init.zeros_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

    def forward(self, c_ab, c_ba, source_image):
        """
        Forward pass to predict the rigid transformation and warp the source image.

        Args:
            c_ab (torch.Tensor): Correlation features from branch A to B, shape (B, 4096).
            c_ba (torch.Tensor): Correlation features from branch B to A, shape (B, 4096).
            source_image (torch.Tensor): The impression to be warped, shape (B, C, H, W).

        Returns:
            warped_image (torch.Tensor): The rigidly aligned impression, shape (B, C, H, W).
            rigid_matrix (torch.Tensor): The predicted rigid affine matrix, shape (B, 2, 3).
        """
        c = torch.cat([c_ab, c_ba], dim=1)
        c = F.relu(self.fc1(c))
        c = F.relu(self.fc2(c))

        params = torch.sigmoid(self.fc_out(c))     # [B, 3] in [0, 1]
        theta = params[:, 0] * 2 * torch.pi - torch.pi
        tx = params[:, 1] * 2.0 - 1.0
        ty = params[:, 2] * 2.0 - 1.0
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        B = c.size(0)

        rigid_matrix = torch.zeros(B, 2, 3, device=c.device, dtype=c.dtype)
        rigid_matrix[:, 0, 0] = cos_t
        rigid_matrix[:, 0, 1] = -sin_t
        rigid_matrix[:, 0, 2] = tx
        rigid_matrix[:, 1, 0] = sin_t
        rigid_matrix[:, 1, 1] = cos_t
        rigid_matrix[:, 1, 2] = ty

        grid = F.affine_grid(rigid_matrix, source_image.size(), align_corners=False)
        warped_image = F.grid_sample(
            source_image,
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=False,
        )

        return warped_image, rigid_matrix
