#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""多种子重复实验（远程 GPU 机用）：YOLOv10-S / YOLOv8-S @1280，配方与本地主实验完全相同，只换 seed。

目的：本地 seed=0 的 v10-S 0.921 vs v8-S 0.943 只各有 1 次结果，补 seed 1/2 后报告 mean±std，
判断 0.022 的差距是否超出随机波动。配方 = s_1280_sgd_e150_clean / v8s_1280_sgd_e150 的 args.yaml。

工作目录 $TT100K_ROOT（默认 ~/tt100k）：proj/ 仓库、raw/ 原始数据、runs/ 训练输出。
环境需预先装好（torch + THU-MIG/yolov10 @ YOLOV10_COMMIT），用法：
    python multiseed_runner.py setup                           # 下 TT100K + 转换 + 指纹校验
    python multiseed_runner.py train v10s:1 v10s:2 v8s:1 v8s:2 # 后台并行启动（已有 last.pt 则自动续训）
    python multiseed_runner.py status                          # 各 run 进度与 val mAP50
    python multiseed_runner.py eval                            # 各 run best.pt 测 test，汇总 mean±std
环境变量 WORKERS 控制每个 run 的 dataloader 进程数（默认 4，与本地一致；内存紧张时调小）。
"""
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # 新版 torch 默认 weights_only，老 ultralytics 读不了

YOLOV10_COMMIT = "453c6e38a51e9d1d5a2aa5fb7f1014a711913397"  # 与本地 D:\Project\yolov10 一致
REPO = "https://github.com/Crescenttttt/deep-learning-cv-practice.git"
DATA_URL = "https://cg.cs.tsinghua.edu.cn/traffic-sign/data_model_code/data.zip"
ROOT = Path(os.environ.get("TT100K_ROOT", "~/tt100k")).expanduser()
PROJ, RAW, RUNS = ROOT / "proj", ROOT / "raw", ROOT / "runs"
DATA_YAML = PROJ / "datasets/tt100k/tt100k.yaml"
EPOCHS = 150
WORKERS = int(os.environ.get("WORKERS", "4"))
# 本地 split 指纹：图像文件名列表 / 标签内容（按 C locale 排序，换行统一为 LF），保证与本地数据逐字节一致
FINGERPRINT = {
    "train": ("098934fea9d2", "ae89948d2fee"),
    "val": ("fe6f9d010b0d", "a52e9edd80f2"),
    "test": ("a2df7da9c77d", "426c29422113"),
}
# 本地 seed=0 结果（test），作为每组的第 1 个样本
LOCAL_SEED0 = {"v10s": (0.921, 0.735), "v8s": (0.943, 0.758)}


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()[:12]


def fingerprint(split: str) -> tuple:
    root = PROJ / "datasets/tt100k"
    imgs = sorted(p.name for p in (root / "images" / split).iterdir())
    labels = sorted(p.name for p in (root / "labels" / split).iterdir())
    img_fp = md5("".join(n + "\n" for n in imgs).encode())
    lab_fp = md5(b"".join((root / "labels" / split / n).read_bytes().replace(b"\r\n", b"\n")
                          for n in labels))
    return img_fp, lab_fp


def setup() -> None:
    if not PROJ.exists():
        sh(f"git clone -q {REPO} {PROJ}")
    RAW.mkdir(parents=True, exist_ok=True)
    if not (RAW / "data/annotations.json").exists():
        sh(f"curl -sS -C - -o {RAW}/data.zip {DATA_URL}")  # 支持断点续传
        print("解压 data.zip ...", flush=True)
        with zipfile.ZipFile(RAW / "data.zip") as z:   # 不依赖系统 unzip
            z.extractall(RAW)
    if not DATA_YAML.exists():
        # 类别表用仓库里已提交的 45 类 tt100k_classes.txt（与本地完全一致），不重跑 filter
        sh(f"cd {PROJ} && {sys.executable} scripts/tt100k_to_yolo.py --data-root {RAW}/data --out datasets/tt100k")
    for split, want in FINGERPRINT.items():
        got = fingerprint(split)
        ok = got == want
        print(f"[fingerprint] {split:5s} images={got[0]} labels={got[1]} {'OK' if ok else f'MISMATCH (want {want})'}")
        if not ok:
            raise SystemExit("数据与本地不一致，停止")
    print("setup 完成，数据与本地逐字节一致")


def run_name(model: str, seed: int) -> str:
    return f"{model}_1280_sgd_e150_seed{seed}"


def epochs_done(name: str) -> int:
    f = RUNS / name / "results.csv"
    return max(0, len(f.read_text().strip().splitlines()) - 1) if f.exists() else 0


def _run(model: str, seed: int) -> None:
    """子进程入口：训练单个 run（与本地 args.yaml 同配方）。"""
    from ultralytics import YOLO, YOLOv10

    name = run_name(model, seed)
    last = RUNS / name / "weights/last.pt"
    cls = YOLOv10 if model == "v10s" else YOLO
    if last.exists():  # 续训：只传 resume，避免 imgsz/batch 被覆盖（见 train.py 注释）
        cls(str(last)).train(resume=True)
        return
    m = YOLOv10.from_pretrained("jameslahm/yolov10s") if model == "v10s" else YOLO("yolov8s.pt")
    m.train(data=str(DATA_YAML), epochs=EPOCHS, imgsz=1280, batch=6, optimizer="SGD", lr0=0.01,
            mosaic=1.0, close_mosaic=10, workers=WORKERS, seed=seed, device=0,
            project=str(RUNS), name=name, exist_ok=True)


def train(specs: list) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {RUNS}")
    for spec in specs:
        model, seed = spec.split(":")
        name = run_name(model, int(seed))
        if epochs_done(name) >= EPOCHS:
            print(f"{name}: 已完成，跳过")
            continue
        log = open(RUNS / f"{name}.log", "a")
        subprocess.Popen([sys.executable, __file__, "_run", model, seed], stdout=log, stderr=subprocess.STDOUT,
                         cwd=PROJ, start_new_session=True)
        print(f"{name}: 已在后台启动，日志 {RUNS / (name + '.log')}")


def status() -> None:
    for d in sorted(p for p in RUNS.iterdir() if p.is_dir()) if RUNS.exists() else []:
        f = d / "results.csv"
        if not f.exists():
            print(f"{d.name}: 尚无 epoch 结果")
            continue
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(f))]
        maps = [float(r["metrics/mAP50(B)"]) for r in rows]
        best = max(range(len(maps)), key=maps.__getitem__)
        print(f"{d.name}: epoch {len(rows)}/{EPOCHS}  val mAP50 last={maps[-1]:.4f}  best={maps[best]:.4f}@e{best + 1}")


def evaluate() -> None:
    from ultralytics import YOLO, YOLOv10

    res = {}
    for d in sorted(p for p in RUNS.iterdir() if p.is_dir() and "_seed" in p.name):
        best = d / "weights/best.pt"
        if epochs_done(d.name) < EPOCHS or not best.exists():
            print(f"{d.name}: 未训完，跳过")
            continue
        cls = YOLOv10 if d.name.startswith("v10s") else YOLO
        r = cls(str(best)).val(data=str(DATA_YAML), split="test", imgsz=1280, device=0,
                                project=str(RUNS / "eval"), name=d.name, exist_ok=True)
        res[d.name] = {"map50": r.box.map50, "map": r.box.map, "mp": r.box.mp, "mr": r.box.mr}
        print(f"{d.name}: {res[d.name]}")
    (RUNS / "test_results.json").write_text(json.dumps(res, indent=2))
    for model, (m50, m) in LOCAL_SEED0.items():
        vals = [(m50, m)] + [(v["map50"], v["map"]) for k, v in res.items() if k.startswith(model + "_")]
        if len(vals) > 1:
            a, b = [x[0] for x in vals], [x[1] for x in vals]
            print(f"{model}: n={len(vals)}  mAP@0.5={statistics.mean(a):.4f}±{statistics.stdev(a):.4f}  "
                  f"mAP@.5:.95={statistics.mean(b):.4f}±{statistics.stdev(b):.4f}  (含本地 seed0)")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "setup":
        setup()
    elif cmd == "train":
        train(args)
    elif cmd == "_run":
        _run(args[0], int(args[1]))
    elif cmd == "status":
        status()
    elif cmd == "eval":
        evaluate()
    else:
        raise SystemExit(__doc__)
