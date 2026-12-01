"""统一推理服务：fastText 与随机森林共用一个前端页面。

启动：
    C:/Users/38189/.conda/envs/dl/python.exe app.py
然后访问 http://127.0.0.1:5000
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import warnings
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory

warnings.filterwarnings("ignore", message="Your stop_words may be inconsistent")

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
FAST_DIR = ROOT_DIR / "fast test"
RF_DIR = ROOT_DIR / "randtrees"
MEDIA_DIR = FAST_DIR / "static"
STATIC_DIR = BASE_DIR / "static"
CLASS_FILE = ROOT_DIR / "01-data" / "class.txt"
MAX_LEN = 5000

LABEL_CN = {
    "finance": "财经",
    "realty": "房产",
    "stocks": "股票",
    "education": "教育",
    "science": "科技",
    "society": "社会",
    "politics": "政治",
    "sports": "体育",
    "game": "游戏",
    "entertainment": "娱乐",
}

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

_state = {"fasttext": None, "rf": None, "classes": None, "ready": {}}
_lock = threading.Lock()


def load_classes() -> list[str]:
    if _state["classes"] is None:
        _state["classes"] = [
            line.strip() for line in CLASS_FILE.read_text(encoding="utf-8").split() if line.strip()
        ]
    return _state["classes"]


def tokenize(text: str) -> str:
    import jieba

    return " ".join(jieba.cut(text))


def get_fasttext():
    """fastText 的 C++ 加载器在 Windows 上打不开含中文的路径，用硬链接映射到 ASCII 临时路径。"""
    if _state["fasttext"] is None:
        import fasttext

        cache_dir = Path(tempfile.gettempdir()) / "toumanfen_fasttext"
        cache_dir.mkdir(parents=True, exist_ok=True)
        link = cache_dir / "model.bin"
        source = FAST_DIR / "model" / "model.bin"
        if not link.exists():
            try:
                os.link(source, link)
            except OSError:
                shutil.copy2(source, link)
        _state["fasttext"] = fasttext.load_model(str(link))
        _state["ready"]["fasttext"] = True
    return _state["fasttext"]


def get_rf():
    if _state["rf"] is None:
        import pickle

        with open(RF_DIR / "modle" / "rf_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open(RF_DIR / "modle" / "rf_tfidf.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        _state["rf"] = (model, vectorizer)
        _state["ready"]["rf"] = True
    return _state["rf"]


def _label_info(raw_label) -> dict:
    label = str(raw_label).replace("__label__", "")
    return {"label": label, "name": LABEL_CN.get(label, label)}


def predict_fasttext(text: str) -> dict:
    started = time.perf_counter()
    labels, probs = get_fasttext().predict(tokenize(text), k=3)
    top = []
    for label, prob in zip(labels, probs):
        info = _label_info(label)
        info["prob"] = round(float(prob), 4)
        top.append(info)
    return {
        **top[0],
        "confidence": top[0]["prob"],
        "top": top,
        "ms": round((time.perf_counter() - started) * 1000, 1),
    }


def predict_rf(text: str) -> dict:
    import numpy as np

    started = time.perf_counter()
    model, vectorizer = get_rf()
    probs = model.predict_proba(vectorizer.transform([tokenize(text)]))[0]
    classes = load_classes()
    order = np.argsort(probs)[::-1][:3]
    top = []
    for i in order:
        raw = model.classes_[i]
        label = classes[int(raw)] if isinstance(raw, (int, np.integer)) else str(raw)
        info = _label_info(label)
        info["prob"] = round(float(probs[i]), 4)
        top.append(info)
    return {
        **top[0],
        "confidence": top[0]["prob"],
        "top": top,
        "ms": round((time.perf_counter() - started) * 1000, 1),
    }


@app.get("/")
def home():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/media/<path:filename>")
def media(filename: str):
    name = Path(filename).name
    if name not in {"bg-poster.jpg", "bg_4k_48fps.webm"}:
        abort(404)
    return send_from_directory(MEDIA_DIR, name)


@app.get("/api/models")
def models():
    return jsonify(
        models=[
            {"id": "fasttext", "name": "fastText", "desc": "字符 n-gram 词向量分类", "loaded": bool(_state["ready"].get("fasttext"))},
            {"id": "rf", "name": "随机森林", "desc": "Jieba 分词 + TF-IDF", "loaded": bool(_state["ready"].get("rf"))},
        ]
    )


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(detail="请求格式错误，请使用 JSON 提交文本"), 400

    text = str(payload.get("text", "")).strip()
    mode = str(payload.get("mode", "all")).lower()
    if mode not in {"all", "fasttext", "rf"}:
        return jsonify(detail="mode 只能是 all、fasttext 或 rf"), 400
    if not text:
        return jsonify(detail="文本内容不能为空"), 400
    if len(text) > MAX_LEN:
        return jsonify(detail=f"文本长度不能超过 {MAX_LEN} 字"), 400

    targets = {"fasttext": predict_fasttext, "rf": predict_rf}
    if mode != "all":
        targets = {mode: targets[mode]}

    results = {}
    started = time.perf_counter()
    for key, fn in targets.items():
        with _lock:
            try:
                results[key] = fn(text)
            except Exception as exc:  # 单个模型失败不影响另一个模型展示
                app.logger.exception("%s 预测失败", key)
                results[key] = {"error": str(exc)}

    agreement = None
    if mode == "all" and all("label" in item for item in results.values()):
        agreement = results["fasttext"]["label"] == results["rf"]["label"]

    return jsonify(
        text=text,
        mode=mode,
        results=results,
        agreement=agreement,
        elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
    )


def warmup() -> None:
    for fn in (get_fasttext, get_rf):
        try:
            with _lock:
                fn()
        except Exception:
            app.logger.exception("模型预热失败")


if __name__ == "__main__":
    threading.Thread(target=warmup, daemon=True).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
