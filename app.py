"""
Field & Player Segmentation - Web App (Flask).

Cho phep user upload anh san bong, server xu ly (tach san + phat hien
cau thu) va tra ve ket qua hien thi tren trang web.

Chay:
    python app.py
Mo browser:
    http://127.0.0.1:5000
"""

import os
import uuid

import cv2
import numpy as np
from flask import Flask, flash, redirect, render_template, request, url_for
from flask import send_from_directory

from main import FieldPlayerSegmenter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SESSION_DIR = os.path.join(BASE_DIR, "sessions")

ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff", ".tif"}

app = Flask(__name__)
app.secret_key = "field_player_segmentation_secret"
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB


def process_image(segmenter, input_path, output_dir):
    """Chay pipeline phan tich va luu tat ca ket qua vao output_dir."""
    image = cv2.imread(input_path)
    if image is None:
        raise ValueError("Khong doc duoc anh dau vao.")
    h, w = image.shape[:2]

    original_path = os.path.join(output_dir, "original.png")
    cv2.imwrite(original_path, image)

    segmenter.learn_field_color(image)
    field_crop, field_mask = segmenter.extract_field(image)

    field_overlay = image.copy()
    green = np.array([0, 200, 0], dtype=np.uint8)
    mask_bool = field_mask > 0
    field_overlay[mask_bool] = field_overlay[mask_bool] * 0.6 + green * 0.4

    field_path = os.path.join(output_dir, "field.png")
    mask_path = os.path.join(output_dir, "field_mask.png")
    overlay_path = os.path.join(output_dir, "field_overlay.png")
    cv2.imwrite(field_path, field_crop)
    cv2.imwrite(mask_path, field_mask)
    cv2.imwrite(overlay_path, field_overlay)

    players, crops = segmenter.detect_players(image, field_mask)

    players_path = os.path.join(output_dir, "players.png")
    if players:
        result = image.copy()
        for p in players:
            x1, y1, x2, y2 = p["bbox"]
            cv2.rectangle(result, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(result, "Player", (x1, max(y1 - 5, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    else:
        result = image.copy()
    cv2.imwrite(players_path, result)

    grid_path = None
    if crops:
        grid_path = os.path.join(output_dir, "players_grid.png")
        cols = min(len(crops), 8)
        rows = (len(crops) + cols - 1) // cols
        cell_h, cell_w = 120, 80
        grid = np.ones((cell_h * rows, cell_w * cols, 3), dtype=np.uint8) * 255
        for i, crop in enumerate(crops):
            r, c = divmod(i, cols)
            ch, cw = crop.shape[:2]
            scale = min(cell_w / max(cw, 1), cell_h / max(ch, 1))
            if scale < 1:
                crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)))
            ch2, cw2 = crop.shape[:2]
            x_off = (cell_w - cw2) // 2
            y_off = (cell_h - ch2) // 2
            grid[r * cell_h + y_off:r * cell_h + y_off + ch2,
                 c * cell_w + x_off:c * cell_w + x_off + cw2] = crop
        cv2.imwrite(grid_path, grid)

    field_area = cv2.countNonZero(field_mask)
    field_ratio = field_area / max(h * w, 1)

    return {
        "original": "original.png",
        "field": "field.png",
        "field_mask": "field_mask.png",
        "field_overlay": "field_overlay.png",
        "players": "players.png",
        "players_grid": "players_grid.png" if grid_path else None,
        "num_players": len(players),
        "image_w": w,
        "image_h": h,
        "field_ratio": round(field_ratio * 100, 1),
        "hsv_low": list(segmenter.lower_green),
        "hsv_high": list(segmenter.upper_green),
    }


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    file = request.files.get("image")
    if file is None or file.filename == "":
        flash("Vui long chon anh de upload.", "error")
        return redirect(url_for("index"))

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXT:
        flash(f"Dinh dang '{ext}' khong ho tro. Ho tro: {', '.join(sorted(ALLOWED_EXT))}", "error")
        return redirect(url_for("index"))

    session_id = uuid.uuid4().hex[:12]
    session_dir = os.path.join(SESSION_DIR, session_id)
    upload_dir = os.path.join(session_dir, "upload")
    output_dir = os.path.join(session_dir, "output")
    os.makedirs(upload_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    input_path = os.path.join(upload_dir, "upload" + ext)
    file.save(input_path)

    image = cv2.imread(input_path)
    if image is None:
        flash("Khong doc duoc anh. Vui long upload anh hop le.", "error")
        return redirect(url_for("index"))

    try:
        segmenter = FieldPlayerSegmenter()
        results = process_image(segmenter, input_path, output_dir)
    except Exception as exc:
        flash(f"Loi khi xu ly anh: {exc}", "error")
        return redirect(url_for("index"))

    return render_template("result.html", session_id=session_id, **results)


@app.route("/sessions/<sid>/output/<path:filename>")
def output_file(sid, filename):
    return send_from_directory(os.path.join(SESSION_DIR, sid, "output"), filename)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    app.run(host="0.0.0.0", port=port, debug=False)
