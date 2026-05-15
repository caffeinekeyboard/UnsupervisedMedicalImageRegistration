import torch
import torch.nn as nn


class AffineAlignmentLoss(nn.Module):
    """
    Combined Loss for Affine Alignment Training.

    The total loss is computed as:
        L_total = L_dice + lambda_reg * L_identity_dev

    where:
        - L_dice         : Soft-Dice image similarity between warped and target.
        - L_identity_dev : mean( (M - I)^2 ) — squared Frobenius deviation from the
                           2x3 identity matrix [[1, 0, 0], [0, 1, 0]], averaged over
                           batch and entries. Zero at the identity transform; grows
                           with scaling, shear, rotation, and translation magnitude.

    This regularizer keeps the affine transform near identity early in training, which
    is helpful because an unconstrained 6-parameter affine head can otherwise wander
    into degenerate (near-singular) configurations before the image-similarity term
    has a chance to constrain it.

    Args:
        lambda_reg (float, optional): Weight for the identity-deviation regularizer.
            Defaults to 0.1.
        eps (float, optional): Epsilon for Dice numerical stability. Defaults to 1e-8.
    """
    def __init__(self, lambda_reg=0.1, eps=1e-8):
        super(AffineAlignmentLoss, self).__init__()
        self.lambda_reg = lambda_reg
        self.eps = eps
        identity = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.register_buffer("identity_matrix", identity)

    def compute_image_dice(self, y_pred, y_true):
        B = y_true.size(0)
        p_flat = y_pred.view(B, -1)
        t_flat = y_true.view(B, -1)
        intersection = torch.sum(p_flat * t_flat, dim=1)
        cardinality = torch.sum(p_flat, dim=1) + torch.sum(t_flat, dim=1)
        dice_score = (2.0 * intersection + self.eps) / (cardinality + self.eps)
        return torch.mean(1.0 - dice_score)

    def compute_affine_regularization(self, affine_matrix):
        """
        Args:
            affine_matrix (torch.Tensor): (B, 2, 3) affine matrix.

        Returns:
            Scalar tensor — mean squared deviation from the 2x3 identity.
        """
        deviation = affine_matrix - self.identity_matrix.unsqueeze(0)
        return torch.mean(deviation ** 2)

    def forward(self, warped_image, target_image, affine_matrix):
        """
        Returns:
            tuple of (total_loss, dice_loss, reg_loss).
        """
        dice_loss = self.compute_image_dice(warped_image, target_image)
        reg_loss = self.compute_affine_regularization(affine_matrix)
        total_loss = dice_loss + self.lambda_reg * reg_loss
        return total_loss, dice_loss, reg_loss
