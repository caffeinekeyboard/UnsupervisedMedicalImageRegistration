import torch
import torch.nn as nn


class RigidAlignmentLoss(nn.Module):
    """
    Combined Loss for Rigid Alignment Training.

    The total loss is computed as:
        L_total = L_dice + lambda_rot * L_rot + lambda_trans * L_trans

    where:
        - L_dice  : Soft-Dice image similarity between warped and target.
        - L_rot   : mean(1 - cos(theta)) — zero at identity rotation, 2 at 180 degrees.
                    Extracted from rigid_matrix[:, 0, 0] which equals cos(theta) by
                    construction in `GumNetRigidAlignment`.
        - L_trans : mean(tx^2 + ty^2) — squared translation magnitude, zero at identity.

    Both regularizers pull the predicted rigid transform toward identity early in
    training, mirroring the role that grid-smoothness plays for the non-linear head.

    Args:
        lambda_rot (float, optional): Weight for the rotation regularizer. Defaults to 0.1.
        lambda_trans (float, optional): Weight for the translation regularizer. Defaults to 0.1.
        eps (float, optional): Epsilon for Dice numerical stability. Defaults to 1e-8.
    """
    def __init__(self, lambda_rot=0.1, lambda_trans=0.1, eps=1e-8):
        super(RigidAlignmentLoss, self).__init__()
        self.lambda_rot = lambda_rot
        self.lambda_trans = lambda_trans
        self.eps = eps

    def compute_image_dice(self, y_pred, y_true):
        B = y_true.size(0)
        p_flat = y_pred.view(B, -1)
        t_flat = y_true.view(B, -1)
        intersection = torch.sum(p_flat * t_flat, dim=1)
        cardinality = torch.sum(p_flat, dim=1) + torch.sum(t_flat, dim=1)
        dice_score = (2.0 * intersection + self.eps) / (cardinality + self.eps)
        return torch.mean(1.0 - dice_score)

    def compute_rigid_regularization(self, rigid_matrix):
        """
        Args:
            rigid_matrix (torch.Tensor): (B, 2, 3) rigid affine matrix produced by
                `GumNetRigidAlignment`. [:, 0, 0] = cos(theta), [:, 0, 2] = tx,
                [:, 1, 2] = ty.

        Returns:
            (rot_loss, trans_loss) tuple of scalar tensors.
        """
        cos_t = rigid_matrix[:, 0, 0]
        tx = rigid_matrix[:, 0, 2]
        ty = rigid_matrix[:, 1, 2]
        rot_loss = torch.mean(1.0 - cos_t)
        trans_loss = torch.mean(tx ** 2 + ty ** 2)
        return rot_loss, trans_loss

    def forward(self, warped_image, target_image, rigid_matrix):
        """
        Returns:
            tuple of (total_loss, dice_loss, rot_loss, trans_loss).
        """
        dice_loss = self.compute_image_dice(warped_image, target_image)
        rot_loss, trans_loss = self.compute_rigid_regularization(rigid_matrix)
        total_loss = dice_loss + self.lambda_rot * rot_loss + self.lambda_trans * trans_loss
        return total_loss, dice_loss, rot_loss, trans_loss
