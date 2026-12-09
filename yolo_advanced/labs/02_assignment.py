"""Hand-calculation companion for DFL, TAL, and the tiny-box candidate mask."""
import torch
from ultralytics.utils.tal import TaskAlignedAssigner, dist2bbox


def decode_box():
    ref = torch.tensor([[21.5, 18.5]])
    bins = torch.arange(16, dtype=torch.float32)
    distribution = torch.zeros(4, 16)
    for side, distance in enumerate([1.625, 1.125, 1.375, 0.375]):
        left = int(distance)
        fraction = distance - left
        distribution[side, left] = 1.0 - fraction
        distribution[side, left + 1] = fraction
    distance = (distribution @ bins).unsqueeze(0)
    box = dist2bbox(distance, ref, xywh=False) * 8
    print("DFL expected distances:", distance.flatten().tolist())
    print("Decoded input-space xyxy:", box.flatten().tolist())


def inspect_assignment():
    gt = torch.tensor([[[159.0, 139.0, 183.0, 151.0]]])
    gt_labels = torch.zeros((1, 1, 1))
    mask_gt = torch.ones((1, 1, 1), dtype=torch.bool)
    anchors = torch.tensor([[172.0, 140.0], [172.0, 148.0], [180.0, 148.0]])

    center = (gt[..., :2] + gt[..., 2:]) / 2
    half_extent = (gt[..., 2:] - gt[..., :2]) / 2
    iou = torch.tensor([[0.42, 0.74, 0.62]])
    radii = iou.sqrt().unsqueeze(-1) * half_extent
    boxes = torch.cat((center - radii, center + radii), dim=-1)
    class_scores = torch.tensor([[[0.90], [0.60], [0.80]]])
    rank = class_scores.squeeze(-1).sqrt() * iou.pow(6)

    for keep in (3, 1):
        assigner = TaskAlignedAssigner(
            topk=3, topk2=keep, num_classes=1, alpha=0.5,
            beta=6.0, stride=[8, 16, 32],
        )
        _, _, target_scores, fg_mask, _ = assigner(
            class_scores, boxes, anchors, gt_labels, gt, mask_gt
        )
        print(f"Final top-k={keep}: positive mask={fg_mask.flatten().tolist()}")
        print("  Soft target scores:", [round(v, 6) for v in target_scores.flatten().tolist()])

    tiny = torch.tensor([[[169.0, 142.0, 175.0, 146.0]]])
    points = torch.tensor([[172.0, 140.0], [172.0, 148.0], [180.0, 140.0], [180.0, 148.0]])
    natural = ((points > tiny[..., :2]) & (points < tiny[..., 2:])).all(-1)
    expanded = assigner.select_candidates_in_gts(points, tiny, mask_gt)
    print("TAL alignment scores:", [round(v, 6) for v in rank.flatten().tolist()])
    print("Tiny box: original mask=", natural.flatten().tolist(),
          "expanded candidate mask=", expanded.flatten().tolist())


if __name__ == "__main__":
    decode_box()
    inspect_assignment()
