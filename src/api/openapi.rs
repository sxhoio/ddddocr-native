pub const INDEX_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DdddOcr API (Rust)</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 760px; margin: 48px auto; padding: 0 20px; color: #1f2937; line-height: 1.6; }
    h1 { margin-bottom: 4px; }
    p.sub { color: #6b7280; margin-top: 0; }
    .links { display: flex; flex-wrap: wrap; gap: 12px; margin: 24px 0; }
    .links a { padding: 10px 16px; border-radius: 8px; background: #111827; color: #fff; text-decoration: none; font-weight: 500; }
    .links a.secondary { background: #f3f4f6; color: #111827; border: 1px solid #d1d5db; }
    code { background: #f3f4f6; padding: 2px 6px; border-radius: 4px; font-size: 0.9em; }
    table { width: 100%; border-collapse: collapse; margin-top: 16px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #e5e7eb; }
    th { font-size: 0.85em; text-transform: uppercase; color: #6b7280; }
  </style>
</head>
<body>
  <h1>DdddOcr API</h1>
  <p class="sub">Standalone Rust binary server powered by Axum &amp; ONNX Runtime (statically linked).</p>
  <div class="links">
    <a href="/docs">Swagger UI (/docs)</a>
    <a class="secondary" href="/openapi.json">OpenAPI JSON</a>
    <a class="secondary" href="/health">Health</a>
    <a class="secondary" href="/config">Config</a>
  </div>
  <table>
    <thead><tr><th>Method</th><th>Endpoint</th><th>Description</th></tr></thead>
    <tbody>
      <tr><td><code>GET</code></td><td><code>/health</code></td><td>Health probe and loaded model summary</td></tr>
      <tr><td><code>GET</code></td><td><code>/config</code></td><td>Runtime configuration, presets, and limits</td></tr>
      <tr><td><code>POST</code></td><td><code>/ocr</code> / <code>/ocr/file</code></td><td>OCR text recognition (JSON, form-urlencoded, or multipart file)</td></tr>
      <tr><td><code>POST</code></td><td><code>/det</code> / <code>/detection</code> / <code>/det/file</code></td><td>YOLOX target detection bounding boxes</td></tr>
      <tr><td><code>POST</code></td><td><code>/slide_match</code></td><td>Canny edge + TM_CCOEFF_NORMED slider matching</td></tr>
      <tr><td><code>POST</code></td><td><code>/slide_comparison</code></td><td>Gap-vs-background difference comparison</td></tr>
      <tr><td><code>POST</code></td><td><code>/set_charset_range</code></td><td>Set or clear default fallback charset range</td></tr>
    </tbody>
  </table>
</body>
</html>
"#;

pub const SWAGGER_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DdddOcr API - Swagger UI</title>
  <link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css" />
</head>
<body>
  <div id="swagger-ui"></div>
  <noscript><p>Enable JavaScript or inspect <a href="/openapi.json">/openapi.json</a> directly.</p></noscript>
  <script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
  <script>
    window.addEventListener('load', () => {
      if (window.SwaggerUIBundle) {
        SwaggerUIBundle({ url: '/openapi.json', dom_id: '#swagger-ui' });
      } else {
        document.getElementById('swagger-ui').innerHTML =
          '<p style="font-family:sans-serif;padding:24px">Offline environment detected. Read the schema at <a href="/openapi.json">/openapi.json</a>.</p>';
      }
    });
  </script>
</body>
</html>
"#;

pub const OPENAPI_JSON: &str = r##"{
  "openapi": "3.0.3",
  "info": {
    "title": "DdddOcr API (Rust)",
    "description": "Standalone Rust single-binary HTTP API for DdddOcr (OCR default/beta/custom, YOLOX target detection, and slide captcha matching).",
    "version": "0.1.0"
  },
  "paths": {
    "/health": {
      "get": {
        "summary": "Health check",
        "responses": { "200": { "description": "Service status and loaded models" } }
      }
    },
    "/config": {
      "get": {
        "summary": "Runtime configuration and presets",
        "responses": { "200": { "description": "Loaded models, limits, color presets, charset presets" } }
      }
    },
    "/ocr": {
      "post": {
        "summary": "OCR text recognition (JSON, multipart/form-data, or application/x-www-form-urlencoded)",
        "parameters": [
          { "name": "model", "in": "query", "schema": { "type": "string", "enum": ["default", "beta", "custom"] } },
          { "name": "beta", "in": "query", "schema": { "type": "boolean" } }
        ],
        "requestBody": {
          "required": true,
          "content": {
            "application/json": {
              "schema": {
                "type": "object",
                "required": ["image"],
                "properties": {
                  "image": { "type": "string", "description": "Base64 image string or data URI" },
                  "model": { "type": "string", "enum": ["default", "beta", "custom"] },
                  "beta": { "type": "boolean" },
                  "probability": { "type": "boolean", "default": false },
                  "png_fix": { "type": "boolean", "default": false },
                  "charset_range": { "description": "Preset 0..=7, string of chars, or array of tokens (alias: charsets)" },
                  "colors": { "type": "array", "items": { "type": "string" } },
                  "custom_color_ranges": { "description": "Named dict {\"name\": [[h,s,v],[h,s,v]]} or list of [[h,s,v],[h,s,v]] pairs" }
                }
              }
            },
            "multipart/form-data": {
              "schema": {
                "type": "object",
                "properties": {
                  "file": { "type": "string", "format": "binary" },
                  "image": { "type": "string", "description": "Base64 image fallback" },
                  "model": { "type": "string", "enum": ["default", "beta", "custom"] },
                  "beta": { "type": "boolean" },
                  "probability": { "type": "boolean" },
                  "png_fix": { "type": "boolean" },
                  "charset_range": { "type": "string", "description": "Preset 0..7, literal chars, or JSON array (alias: charsets)" },
                  "colors": { "type": "string", "description": "Comma-separated names or JSON array" },
                  "custom_color_ranges": { "type": "string", "description": "JSON string" }
                }
              }
            },
            "application/x-www-form-urlencoded": {
              "schema": {
                "type": "object",
                "required": ["image"],
                "properties": {
                  "image": { "type": "string", "description": "Base64 image string or data URI" },
                  "model": { "type": "string", "enum": ["default", "beta", "custom"] },
                  "beta": { "type": "boolean" },
                  "probability": { "type": "boolean" },
                  "png_fix": { "type": "boolean" },
                  "charset_range": { "type": "string", "description": "Preset 0..7, literal chars, or JSON array (alias: charsets)" },
                  "colors": { "type": "string", "description": "Comma-separated names, JSON array, or repeated colors fields" },
                  "custom_color_ranges": { "type": "string", "description": "JSON string" }
                }
              }
            }
          }
        },
        "responses": { "200": { "description": "Recognized text or probability payload" } }
      }
    },
    "/ocr/file": {
      "post": {
        "summary": "OCR text recognition via multipart upload",
        "responses": { "200": { "description": "Recognized text or probability payload" } }
      }
    },
    "/det": {
      "post": {
        "summary": "YOLOX target detection (JSON, multipart/form-data, or x-www-form-urlencoded; alias: /detection)",
        "parameters": [
          { "name": "score_threshold", "in": "query", "schema": { "type": "number", "default": 0.1 } },
          { "name": "nms_threshold", "in": "query", "schema": { "type": "number", "default": 0.45 } }
        ],
        "requestBody": {
          "required": true,
          "content": {
            "application/json": {
              "schema": {
                "type": "object",
                "required": ["image"],
                "properties": {
                  "image": { "type": "string" },
                  "score_threshold": { "type": "number" },
                  "nms_threshold": { "type": "number" }
                }
              }
            },
            "multipart/form-data": {
              "schema": {
                "type": "object",
                "properties": {
                  "file": { "type": "string", "format": "binary" },
                  "image": { "type": "string" },
                  "score_threshold": { "type": "number" },
                  "nms_threshold": { "type": "number" }
                }
              }
            },
            "application/x-www-form-urlencoded": {
              "schema": {
                "type": "object",
                "required": ["image"],
                "properties": {
                  "image": { "type": "string", "description": "Base64 image string or data URI" },
                  "score_threshold": { "type": "number" },
                  "nms_threshold": { "type": "number" }
                }
              }
            }
          }
        },
        "responses": { "200": { "description": "List of [x1, y1, x2, y2] boxes" } }
      }
    },
    "/detection": {
      "post": {
        "summary": "Alias of /det (compatible with ddddocr-fastapi)",
        "responses": { "200": { "description": "List of [x1, y1, x2, y2] boxes" } }
      }
    },
    "/det/file": {
      "post": {
        "summary": "Target detection via multipart upload",
        "responses": { "200": { "description": "List of [x1, y1, x2, y2] boxes" } }
      }
    },
    "/slide_match": {
      "post": {
        "summary": "Slider captcha edge matching (JSON, multipart/form-data, or x-www-form-urlencoded)",
        "requestBody": {
          "required": true,
          "content": {
            "application/json": {
              "schema": {
                "type": "object",
                "required": ["target_image", "background_image"],
                "properties": {
                  "target_image": { "type": "string", "description": "Alias: target" },
                  "background_image": { "type": "string", "description": "Alias: background" },
                  "simple_target": { "type": "boolean", "default": false }
                }
              }
            },
            "multipart/form-data": {
              "schema": {
                "type": "object",
                "properties": {
                  "target_file": { "type": "string", "format": "binary" },
                  "background_file": { "type": "string", "format": "binary" },
                  "target": { "type": "string" },
                  "background": { "type": "string" },
                  "simple_target": { "type": "boolean" }
                }
              }
            },
            "application/x-www-form-urlencoded": {
              "schema": {
                "type": "object",
                "required": ["target_image", "background_image"],
                "properties": {
                  "target_image": { "type": "string", "description": "Alias: target" },
                  "background_image": { "type": "string", "description": "Alias: background" },
                  "simple_target": { "type": "boolean" }
                }
              }
            }
          }
        },
        "responses": { "200": { "description": "Matched coordinates and confidence" } }
      }
    },
    "/slide_comparison": {
      "post": {
        "summary": "Slider captcha gap-vs-full-background difference comparison",
        "requestBody": {
          "required": true,
          "content": {
            "application/json": {
              "schema": {
                "type": "object",
                "required": ["target_image", "background_image"],
                "properties": {
                  "target_image": { "type": "string", "description": "Alias: target" },
                  "background_image": { "type": "string", "description": "Alias: background" },
                  "threshold": { "type": "integer", "default": 80, "minimum": 0, "maximum": 255 }
                }
              }
            },
            "multipart/form-data": {
              "schema": {
                "type": "object",
                "properties": {
                  "target_file": { "type": "string", "format": "binary" },
                  "background_file": { "type": "string", "format": "binary" },
                  "target": { "type": "string" },
                  "background": { "type": "string" },
                  "threshold": { "type": "integer", "default": 80 }
                }
              }
            },
            "application/x-www-form-urlencoded": {
              "schema": {
                "type": "object",
                "required": ["target_image", "background_image"],
                "properties": {
                  "target_image": { "type": "string", "description": "Alias: target" },
                  "background_image": { "type": "string", "description": "Alias: background" },
                  "threshold": { "type": "integer", "default": 80 }
                }
              }
            }
          }
        },
        "responses": { "200": { "description": "Detected gap coordinate [x, y]" } }
      }
    },
    "/set_charset_range": {
      "post": {
        "summary": "Set or clear default fallback charset range",
        "requestBody": {
          "required": true,
          "content": {
            "application/json": {
              "schema": {
                "type": "object",
                "properties": {
                  "charset_range": { "nullable": true, "description": "Preset 0..=7, string, list of tokens, or null to clear" }
                }
              }
            },
            "application/x-www-form-urlencoded": {
              "schema": {
                "type": "object",
                "properties": {
                  "charset_range": { "type": "string", "description": "Preset 0..7, string, JSON array, or empty/null to clear (alias: charsets)" }
                }
              }
            }
          }
        },
        "responses": { "200": { "description": "Updated charset range" } }
      }
    }
  }
}
"##;
