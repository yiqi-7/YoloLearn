"""Compare YOLOv8 and YOLO26, then optionally export four named ONNX variants."""
import argparse
from collections import Counter
import shutil
from pathlib import Path

from ultralytics import YOLO

MODES = (
    ("v8_dense", "yolov8n.pt", None),
    ("y26_dense", "yolo26n.pt", None),
    ("y26_e2e", "yolo26n.pt", False),
    ("y26_embedded_nms", "yolo26n.pt", True),
)
SAMPLE = Path(__file__).resolve().parents[1] / "bus.jpg"


def predict(conf):
    for label, weight, use_nms in MODES[:3]:
        model = YOLO(weight)
        result = model.predict(
            SAMPLE, imgsz=640, rect=False, conf=conf, iou=0.70,
            nms=use_nms, device="cpu", max_det=300, verbose=False,
        )[0]
        counts = Counter(result.names[int(c)] for c in result.boxes.cls)
        scores = [round(float(x), 3) for x in result.boxes.conf]
        print(label, dict(counts), "scores=", scores)


def export_models():
    import onnxruntime as ort

    output_dir = Path("advanced_exports")
    output_dir.mkdir(exist_ok=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    for label, weight, use_nms in MODES:
        path = Path(YOLO(weight).export(
            format="onnx", imgsz=640, batch=1, dynamic=False,
            simplify=False, opset=17, device="cpu", max_det=300,
            nms=use_nms, conf=0.25, iou=0.70,
        ))
        target = output_dir / f"{label}.onnx"
        shutil.move(path, target)
        session = ort.InferenceSession(
            str(target), sess_options=options, providers=["CPUExecutionProvider"]
        )
        print("Contract:", target, session.get_inputs()[0].shape, session.get_outputs()[0].shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    predict(args.conf)
    if args.export:
        export_models()
