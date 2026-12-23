# Models Directory

Place external ONNX models here (mounted to `/app/models` in Docker or specified via `--models-dir` / `DDDDOCR_MODELS_DIR`):

- `common_old.onnx` — Default OCR model (13 MB)
- `common.onnx` — Beta OCR model (52 MB)
- `common_det.onnx` — Target detection model (19 MB, YOLOX 416×416)

Custom models trained with `dddd_trainer` can also be loaded via `--custom-model <path.onnx>` and `--custom-charset <path.json>`.
The `.onnx` files are ignored by git. Run `make download-models` to fetch and SHA256-verify the official `sml2h3/ddddocr` (v1.6.1) models automatically.
