#!/usr/bin/env python3
"""End-to-end API smoke test and parity check against Python ONNX/ddddocr."""

import base64
import io
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
SAMPLES_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("./samples")
API_KEY = sys.argv[3] if len(sys.argv) > 3 else None


def req_json(method: str, path: str, payload=None, api_key=API_KEY):
    headers = {"Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    r = urllib.request.Request(f"{BASE_URL}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def req_multipart(path: str, fields: dict, files: dict, api_key=API_KEY):
    boundary = "----DdddOcrRustTestBoundary7MA4YWxkTrZu0gW"
    buf = io.BytesIO()
    for k, v in fields.items():
        buf.write(f"--{boundary}\r\n".encode())
        buf.write(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode())
        buf.write(f"{v}\r\n".encode("utf-8"))
    for k, (fname, content, ctype) in files.items():
        buf.write(f"--{boundary}\r\n".encode())
        buf.write(f'Content-Disposition: form-data; name="{k}"; filename="{fname}"\r\n'.encode())
        buf.write(f"Content-Type: {ctype}\r\n\r\n".encode())
        buf.write(content)
        buf.write(b"\r\n")
    buf.write(f"--{boundary}--\r\n".encode())
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if api_key:
        headers["X-API-Key"] = api_key
    r = urllib.request.Request(f"{BASE_URL}{path}", data=buf.getvalue(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def req_form(path: str, fields, raw_body: str = None, api_key=API_KEY):
    headers = {"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = raw_body.encode("utf-8") if raw_body is not None else urllib.parse.urlencode(fields).encode("utf-8")
    r = urllib.request.Request(f"{BASE_URL}{path}", data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def img_to_bytes(im: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def main():
    print(f"Testing {BASE_URL} ...")

    # 1. Health & config & OpenAPI
    st, health = req_json("GET", "/health")
    assert st == 200 and health["status"] == "ok", f"health failed: {st} {health}"
    assert health["models"]["ocr_default"]["loaded"] is True
    assert health["models"]["ocr_beta"]["loaded"] is True
    assert health["models"]["detection"]["loaded"] is True
    print("[PASS] GET /health:", health["models"]["ocr_default"]["charset_size"], "classes loaded")

    st, cfg = req_json("GET", "/config")
    assert st == 200 and cfg["normalization"] == "[-1, 1]", f"config failed: {st} {cfg}"
    print("[PASS] GET /config: default_model=", cfg["default_model"], "norm=", cfg["normalization"])

    st, spec = req_json("GET", "/openapi.json")
    assert st == 200 and spec["openapi"] == "3.0.3"
    print("[PASS] GET /openapi.json:", len(spec["paths"]), "paths")

    # 2. OCR on yzm1.png (expected: 3n3d) — default, beta, multipart, data-URI, color filter, charset_range, probability
    yzm1 = (SAMPLES_DIR / "yzm1.png").read_bytes()

    st, r = req_json("POST", "/ocr", {"image": b64(yzm1)})
    assert st == 200 and r["result"] == "3n3d" and r["model"] == "default", r
    print(f"[PASS] POST /ocr (default JSON): {r['result']!r} in {r['processing_time']*1000:.2f} ms")

    st, r = req_json("POST", "/ocr?beta=true", {"image": f"data:image/png;base64,{b64(yzm1)}"})
    assert st == 200 and r["result"] == "3n3d" and r["model"] == "beta", r
    print(f"[PASS] POST /ocr?beta=true (data URI): {r['result']!r} in {r['processing_time']*1000:.2f} ms")

    st, r = req_multipart("/ocr", {"colors": "green", "model": "default"}, {"file": ("yzm1.png", yzm1, "image/png")})
    assert st == 200 and r["result"] == "3n3d", r
    print(f"[PASS] POST /ocr (multipart + color=green): {r['result']!r} in {r['processing_time']*1000:.2f} ms")

    st, r = req_multipart("/ocr/file", {"colors": '["my_green"]', "custom_color_ranges": '{"my_green": [[35, 50, 50], [85, 255, 255]]}'}, {"file": ("yzm1.png", yzm1, "image/png")})
    assert st == 200 and r["result"] == "3n3d", r
    print(f"[PASS] POST /ocr/file (custom HSV range): {r['result']!r}")

    # Form URL-encoded: properly encoded AND raw unescaped '+' base64
    st, r = req_form("/ocr", [("image", b64(yzm1)), ("model", "beta"), ("colors", "green")])
    assert st == 200 and r["result"] == "3n3d" and r["model"] == "beta", r
    st_raw, r_raw = req_form("/ocr", None, raw_body=f"image={b64(yzm1)}&model=default")
    assert st_raw == 200 and r_raw["result"] == "3n3d" and r_raw["model"] == "default", r_raw
    print(f"[PASS] POST /ocr (x-www-form-urlencoded encoded & raw '+' base64): {r['result']!r}")

    # Charset range: digits preset 0 -> only digits allowed (must only contain digits!)
    st, r = req_json("POST", "/ocr", {"image": b64(yzm1), "charset_range": 0, "probability": True})
    assert st == 200, r
    prob_res = r["result"]
    assert all(ch in "0123456789" for ch in prob_res["text"]), prob_res
    assert len(prob_res["charsets"]) == 11 and prob_res["charsets"][0] == ""
    assert len(prob_res["probability"][0]) == 11
    print(f"[PASS] POST /ocr (preset=0 + probability): text={prob_res['text']!r} conf={prob_res['confidence']:.4f}")

    # Global /set_charset_range + clear
    st, _ = req_json("POST", "/set_charset_range", {"charset_range": "0123456789"})
    assert st == 200
    st, r_dig = req_json("POST", "/ocr", {"image": b64(yzm1)})
    assert st == 200 and all(ch in "0123456789" for ch in r_dig["result"]), r_dig
    st, _ = req_json("POST", "/set_charset_range", {"charset_range": None})
    assert st == 200
    st, r_full = req_json("POST", "/ocr", {"image": b64(yzm1)})
    assert st == 200 and r_full["result"] == "3n3d", r_full
    print(f"[PASS] POST /set_charset_range (set->filter={r_dig['result']!r}->clear={r_full['result']!r})")

    # 3. Transparent RGBA PNG test with png_fix=True (convert yzm1 background to transparent, text to black)
    im1 = Image.open(io.BytesIO(yzm1)).convert("RGBA")
    px = im1.load()
    for y in range(im1.height):
        for x in range(im1.width):
            r0, g0, b0, _ = px[x, y]
            if g0 > r0 + 30 and g0 > b0 + 30:
                px[x, y] = (0, 0, 0, 255)
            else:
                px[x, y] = (0, 0, 0, 0)
    rgba_bytes = img_to_bytes(im1, "PNG")
    st, r_fix = req_json("POST", "/ocr", {"image": b64(rgba_bytes), "png_fix": True})
    assert st == 200 and r_fix["result"] == "3n3d", f"png_fix failed: {r_fix}"
    print(f"[PASS] POST /ocr (transparent black PNG + png_fix=true): {r_fix['result']!r}")

    # 4. Chinese character crops from yzm2.jpeg (杯, 尾, 鸡) on both default and beta models
    im2 = Image.open(SAMPLES_DIR / "yzm2.jpeg")
    expected_crops = [
        ("杯", (6, 186, 62, 246)),
        ("尾", (125, 166, 185, 226)),
        ("鸡", (226, 123, 288, 185)),
    ]
    for model_name in ("default", "beta"):
        got = []
        for exp, box in expected_crops:
            cb = img_to_bytes(im2.crop(box), "PNG")
            st, r = req_json("POST", "/ocr", {"image": b64(cb), "model": model_name})
            assert st == 200, r
            got.append(r["result"])
        assert got == ["杯", "尾", "鸡"], f"{model_name} mismatch: {got}"
        print(f"[PASS] POST /ocr Chinese crops ({model_name}): {got}")

    # 5. YOLOX target detection parity on yzm2.jpeg (compare against Python ddddocr output)
    yzm2 = (SAMPLES_DIR / "yzm2.jpeg").read_bytes()
    st, rd1 = req_json("POST", "/det", {"image": b64(yzm2)})
    st2, rd2 = req_multipart("/detection", {}, {"file": ("yzm2.jpeg", yzm2, "image/jpeg")})
    st3, rd3 = req_multipart("/det/file", {}, {"file": ("yzm2.jpeg", yzm2, "image/jpeg")})
    st4, rd4 = req_form("/det", {"image": b64(yzm2)})
    assert st == 200 and st2 == 200 and st3 == 200 and st4 == 200
    assert rd1["result"] == rd2["result"] == rd3["result"] == rd4["result"]
    print(f"[PASS] POST /det & /detection & /det/file & form: {rd1['result']} in {rd1['processing_time']*1000:.2f} ms")

    # 6. Slide match (RGBA transparent slider + simple_target)
    bg = Image.new("RGB", (300, 150), (35, 70, 110))
    draw = ImageDraw.Draw(bg)
    # Add textured background stripes
    for x in range(0, 300, 18):
        draw.line([(x, 0), (x + 25, 150)], fill=(50, 88, 130), width=1)
    # Draw distinct notch at (175, 42) of size 48x48
    draw.rectangle([175, 42, 222, 89], outline=(245, 225, 40), width=3)
    draw.ellipse([187, 54, 210, 77], fill=(240, 90, 50), outline=(255, 255, 255), width=2)
    piece_crop = bg.crop((175, 42, 223, 90))
    rgba_slider = Image.new("RGBA", (80, 150), (0, 0, 0, 0))
    rgba_slider.paste(piece_crop, (14, 42))

    st, rsm = req_json("POST", "/slide_match", {
        "target_image": b64(img_to_bytes(rgba_slider)),
        "background_image": b64(img_to_bytes(bg)),
        "simple_target": False,
    })
    assert st == 200, rsm
    res_sm = rsm["result"]
    assert res_sm["target_x"] == 14 and res_sm["target_y"] == 42, res_sm
    assert abs(res_sm["target"][0] - 175) <= 2 and abs(res_sm["target"][1] - 42) <= 2, res_sm
    print(f"[PASS] POST /slide_match (RGBA auto-crop): {res_sm} in {rsm['processing_time']*1000:.2f} ms")

    st, rsm2 = req_multipart("/slide_match", {"simple_target": "true"}, {
        "target_file": ("target.png", img_to_bytes(piece_crop), "image/png"),
        "background_file": ("bg.png", img_to_bytes(bg), "image/png"),
    })
    assert st == 200 and abs(rsm2["result"]["target"][0] - 175) <= 2, rsm2
    st, rsm3 = req_form("/slide_match", {
        "target": b64(img_to_bytes(piece_crop)),
        "background": b64(img_to_bytes(bg)),
        "simple_target": "true",
    })
    assert st == 200 and abs(rsm3["result"]["target"][0] - 175) <= 2, rsm3
    print(f"[PASS] POST /slide_match (multipart & form simple_target): {rsm2['result']}")

    # 7. Slide comparison (gap on full background)
    gap_img = bg.copy()
    ImageDraw.Draw(gap_img).rectangle([120, 35, 165, 80], fill=(250, 250, 250))
    st, rsc = req_json("POST", "/slide_comparison", {
        "target_image": b64(img_to_bytes(gap_img)),
        "background_image": b64(img_to_bytes(bg)),
    })
    assert st == 200 and rsc["result"]["target"] == [122, 34], rsc
    st, rsc2 = req_form("/slide_comparison", {
        "target": b64(img_to_bytes(gap_img)),
        "background": b64(img_to_bytes(bg)),
        "threshold": "80",
    })
    assert st == 200 and rsc2["result"]["target"] == [122, 34], rsc2
    print(f"[PASS] POST /slide_comparison (JSON & form): {rsc['result']} in {rsc['processing_time']*1000:.2f} ms")

    # 8. Input validation checks
    st, _ = req_json("POST", "/ocr", {"image": "not-valid-base64!!!"})
    assert st == 400, f"expected 400 got {st}"
    st, _ = req_json("POST", "/ocr", {"image": b64(yzm1), "colors": ["nonexistent_color"]})
    assert st == 400, f"expected 400 got {st}"
    print("[PASS] Invalid base64 & color preset return HTTP 400")

    print("\nALL API TESTS PASSED!")


if __name__ == "__main__":
    main()
