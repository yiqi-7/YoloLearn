"""Inspect the Ultralytics 8.4.142 detection heads and their raw tensor shapes."""
import torch
from ultralytics import YOLO, __version__


def show_raw(name, branch):
    print(f"  {name} boxes={tuple(branch['boxes'].shape)}, "
          f"scores={tuple(branch['scores'].shape)}")


def trace(weight):
    model = YOLO(weight).model.eval()
    head = model.model[-1]
    print(f"\n{weight}: stride={[int(s) for s in head.stride]}, reg_max={head.reg_max}")

    def show_inputs(_, args):
        print("  Detect inputs:", [tuple(feature.shape) for feature in args[0]])

    hook = head.register_forward_pre_hook(show_inputs)
    try:
        head.end2end = False
        with torch.inference_mode():
            dense, raw = model(torch.zeros(1, 3, 640, 640))
            print("  Dense decoded:", tuple(dense.shape))
            if "one2one" in raw:
                show_raw("one2many", raw["one2many"])
                show_raw("one2one", raw["one2one"])
                head.end2end = True
                selected, _ = model(torch.zeros(1, 3, 640, 640))
                print("  One-to-one selected:", tuple(selected.shape))
            else:
                show_raw("single head", raw)
    finally:
        hook.remove()

    if getattr(head, "one2one_cv2", None) is not None:
        head.train()
        head.requires_grad_(True)
        channels = [branch[0].conv.in_channels for branch in head.cv2]
        features = [torch.randn(1, c, 4, 4, requires_grad=True) for c in channels]
        loss = head(features)["one2one"]["boxes"].mean()
        loss.backward()
        head_received_grad = head.one2one_cv2[0][-1].weight.grad is not None
        upstream_received_grad = any(x.grad is not None for x in features)
        print("  One-to-one head received gradient:", head_received_grad)
        print("  Shared feature inputs received gradient:", upstream_received_grad)


if __name__ == "__main__":
    print("Ultralytics:", __version__)
    trace("yolov8n.pt")
    trace("yolo26n.pt")
