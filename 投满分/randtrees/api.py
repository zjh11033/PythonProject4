from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from model_predict_fn import model_predict

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = Flask(
    __name__,
    static_folder=str(STATIC_DIR),
    static_url_path="/static",
)


@app.get("/")
def home():
    return send_from_directory(STATIC_DIR, "index.html")


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        return jsonify(detail="请求格式错误，请使用 JSON 提交文本"), 400

    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify(detail="文本内容不能为空"), 400
    if len(text) > 5000:
        return jsonify(detail="文本长度不能超过 5000 字"), 400

    try:
        label = model_predict(text)
        return jsonify(label=label, text=text)
    except Exception as exc:
        app.logger.exception("模型预测失败")
        return jsonify(detail=f"模型预测失败：{exc}"), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
