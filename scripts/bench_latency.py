#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""部署口径端到端延迟对比：YOLOv10-S（one2one，无 NMS）vs YOLOv8-S（需 NMS），同 1280 输入。

与 ablation_nms.py 的区别：那个用 val()（conf=0.001，NMS 负担被放大）测同一权重两条推理路径；
本脚本用 predict()（batch=1、conf=0.25、FP16），模拟车载逐帧推理，比较两种架构的真实端到端延迟。

用法：
    python scripts/bench_latency.py \
        --weights runs/detect/s_1280_sgd_e150_clean/weights/best.pt runs/detect/v8s_1280_sgd_e150/weights/best.pt
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def bench(weights: str, images: list, imgsz: int, warmup: int, half: bool) -> dict:
    import torch
    from ultralytics import YOLO, YOLOv10

    ckpt = torch.load(weights, map_location="cpu")
    head = type(ckpt["model"].model[-1]).__name__
    model = (YOLOv10 if "v10" in head.lower() else YOLO)(weights)
    kw = dict(imgsz=imgsz, conf=0.25, half=half, device=0, verbose=False)
    for img in images[:warmup]:
        model.predict(img, **kw)
    pre, inf, post, wall = [], [], [], []
    for img in images:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = model.predict(img, **kw)[0]
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - t0) * 1000)
        pre.append(r.speed["preprocess"])
        inf.append(r.speed["inference"])
        post.append(r.speed["postprocess"])
    med = statistics.median
    return {"head": head, "pre": med(pre), "inf": med(inf), "post": med(post), "wall": med(wall)}


def main() -> int:
    p = argparse.ArgumentParser(description="v10 vs v8 端到端延迟（部署口径）")
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--images", default="datasets/tt100k/images/test")
    p.add_argument("--n", type=int, default=300, help="计时图片数")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--fp32", action="store_true", help="默认 FP16，加此项改 FP32")
    args = p.parse_args()

    images = [str(x) for x in sorted(Path(args.images).glob("*.jpg"))[: args.n]]
    print(f"{len(images)} 张图，imgsz={args.imgsz}，batch=1，conf=0.25，{'FP32' if args.fp32 else 'FP16'}，取中位数 (ms/图)")
    print(f"{'权重':<45} {'头':<12} {'预处理':>7} {'推理':>7} {'后处理':>7} {'三段和':>7} {'墙钟':>7}")
    for w in args.weights:
        s = bench(w, images, args.imgsz, args.warmup, not args.fp32)
        total = s["pre"] + s["inf"] + s["post"]
        print(f"{w[-45:]:<45} {s['head']:<12} {s['pre']:>7.2f} {s['inf']:>7.2f} {s['post']:>7.2f} {total:>7.2f} {s['wall']:>7.2f}")
    print("注：墙钟含读图/解码；后处理列的差即 NMS 开销。两模型交替多跑几次可确认稳定性。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
