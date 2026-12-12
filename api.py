from functools import lru_cache
import gc
import io
import threading
import time
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
import numpy as np
from PIL import Image
import tensorflow as tf

from config import BREEDS, CLASSES, IMG_SIZE, PREPROCESS_MAP, TFLITE_DIR, get_available_models

app = FastAPI(
    title="Dog Breed Classification API (TFLite)",
    description="API لتصنيف فصائل الكلاب باستخدام موديلات TFLite الخفيفة",
    version="1.1.0",
)

_model_lock = threading.Lock()
_active_model_name: str | None = None
_active_interpreter: tf.lite.Interpreter | None = None


@lru_cache(maxsize=8)
def _resolve_tflite_path(name: str) -> str:
  model_path = TFLITE_DIR / f"{name}.tflite"
  if not model_path.exists():
    raise FileNotFoundError(f"ملف TFLite '{name}.tflite' غير موجود في {model_path}")
  return str(model_path)


def get_tflite_interpreter(name: str) -> tf.lite.Interpreter:
  global _active_interpreter, _active_model_name

  try:
    resolved_path = _resolve_tflite_path(name)
  except FileNotFoundError as exc:
    raise HTTPException(status_code=404, detail=str(exc))

  with _model_lock:
    if _active_interpreter is not None and _active_model_name == name:
      return _active_interpreter

    if _active_interpreter is not None:
      _active_interpreter = None
      _active_model_name = None
      tf.keras.backend.clear_session()
      gc.collect()

    interpreter = tf.lite.Interpreter(model_path=resolved_path)
    interpreter.allocate_tensors()
    _active_interpreter = interpreter
    _active_model_name = name
    return _active_interpreter


@app.get("/health")
def health():
  return {
      "status": "ok",
      "backend": "tflite",
      "models_count": len(get_available_models()),
      "active_model": _active_model_name,
  }


@app.get("/models")
def list_models():
  return {
      "models": get_available_models(),
      "active_model": _active_model_name,
      "breeds": BREEDS,
  }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form("mobilenetv2"),
):
  t0 = time.perf_counter()
  name = model_name.lower().strip()
  interpreter = get_tflite_interpreter(name)

  raw_bytes = await file.read()
  try:
    img = (
        Image.open(io.BytesIO(raw_bytes))
        .convert("RGB")
        .resize((IMG_SIZE, IMG_SIZE))
    )
  except Exception:
    raise HTTPException(status_code=400, detail="ملف الصورة غير صالح")

  input_details = interpreter.get_input_details()
  output_details = interpreter.get_output_details()
  expected_dtype = input_details[0]["dtype"]

  arr = np.asarray(img, dtype=np.float32)[None, ...]
  preprocess_fn = PREPROCESS_MAP.get(name, lambda x: x)
  processed = np.asarray(preprocess_fn(arr), dtype=expected_dtype)

  # لو الموديل TFLite مكمّم (quantized) بـ uint8 أو int8 بنحول القيم حسب scale و zero_point
  if np.issubdtype(expected_dtype, np.integer):
    scale, zero_point = input_details[0]["quantization"]
    if scale and scale > 0:
      processed = np.clip(
          np.round(processed / scale + zero_point),
          np.iinfo(expected_dtype).min,
          np.iinfo(expected_dtype).max,
      ).astype(expected_dtype)
    else:
      processed = processed.astype(expected_dtype)

  interpreter.set_tensor(input_details[0]["index"], processed)
  interpreter.invoke()
  raw_out = interpreter.get_tensor(output_details[0]["index"])[0]

  # فك التكميم للمخرجات لو كانت integer
  if np.issubdtype(raw_out.dtype, np.integer):
    out_scale, out_zero = output_details[0]["quantization"]
    if out_scale and out_scale > 0:
      probs = (raw_out.astype(np.float32) - out_zero) * out_scale
    else:
      probs = raw_out.astype(np.float32)
  else:
    probs = raw_out.astype(np.float32)

  top_k = min(3, len(probs))
  top_indices = np.argsort(probs)[::-1][:top_k]

  top_predictions = [
      {
          "breed": (
              BREEDS[int(idx)] if int(idx) < len(BREEDS) else f"Class {idx}"
          ),
          "raw_class": (
              CLASSES[int(idx)] if int(idx) < len(CLASSES) else f"class_{idx}"
          ),
          "confidence": float(probs[int(idx)]),
      }
      for idx in top_indices
  ]

  elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
  return {
      "model": name,
      "predicted_breed": top_predictions[0]["breed"],
      "confidence": top_predictions[0]["confidence"],
      "top_3": top_predictions,
      "inference_time_ms": elapsed_ms,
  }




# from functools import lru_cache
# import gc
# import io
# import threading
# import time
# from fastapi import FastAPI, File, Form, HTTPException, UploadFile
# import numpy as np
# from PIL import Image
# import tensorflow as tf

# from config import BREEDS, CLASSES, IMG_SIZE, MODELS_DIR, PREPROCESS_MAP, get_available_models

# app = FastAPI(
#     title="Dog Breed Classification API",
#     description="API for classifying dog breeds with support for selecting different models",
#     version="1.0.0",
# )

# # predict model,  empty memory fot multy orders
# _model_lock = threading.Lock()
# _active_model_name: str | None = None
# _active_model: tf.keras.Model | None = None


# @lru_cache(maxsize=8)
# def _resolve_model_path(name: str) -> str:
#   """Cache for checking model path and normalizing name."""
#   model_path = MODELS_DIR / f"{name}.keras"
#   if not model_path.exists():
#     raise FileNotFoundError(f"Model '{name}' not found in {model_path}")
#   return str(model_path)


# def get_model_instance(model_name: str) -> tuple[str, tf.keras.Model]:
#   """
#        active one model in memory to avoid memory leak and OOM errors.
#     work: clear_session + gc.collect : replace different models.
#     """
#   global _active_model, _active_model_name

#   name = model_name.lower().strip()
#   try:
#     resolved_path = _resolve_model_path(name)
#   except FileNotFoundError as exc:
#     raise HTTPException(status_code=404, detail=str(exc))

#   with _model_lock:
#     if _active_model is not None and _active_model_name == name:
#       return name, _active_model

#     #  empty last model in memory from the RAM before loading the new model
#     if _active_model is not None:
#       _active_model = None
#       _active_model_name = None
#       tf.keras.backend.clear_session()
#       gc.collect()

#     loaded = tf.keras.models.load_model(resolved_path, compile=False)
#     _active_model = loaded
#     _active_model_name = name
#     return name, _active_model


# @app.get("/health")
# def health():
#   return {
#       "status": "ok",
#       "models_count": len(get_available_models()),
#       "active_model": _active_model_name,
#   }


# @app.get("/models")
# def list_models():
#   available = get_available_models()
#   return {
#       "models": available,
#       "active_model": _active_model_name,
#       "breeds": BREEDS,
#   }


# @app.post("/predict")
# async def predict(
#     file: UploadFile = File(...),
#     model_name: str = Form("mobilenetv2"),
# ):
#   t0 = time.perf_counter()
#   name, model = get_model_instance(model_name)

#   raw_bytes = await file.read()
#   try:
#     img = (
#         Image.open(io.BytesIO(raw_bytes))
#         .convert("RGB")
#         .resize((IMG_SIZE, IMG_SIZE))
#     )
#   except Exception:
#     raise HTTPException(status_code=400, detail=" invalid image file")

#   arr = np.asarray(img, dtype=np.float32)[None, ...]
#   preprocess_fn = PREPROCESS_MAP.get(name, lambda x: x)
#   x = tf.cast(preprocess_fn(arr), tf.float32)

#   #  model.predict on CPU
#   outputs = model(x, training=False)
#   probs = outputs.numpy()[0] if hasattr(outputs, "numpy") else np.asarray(outputs)[0]

#   top_k = min(3, len(probs))
#   top_indices = np.argsort(probs)[::-1][:top_k]

#   top_predictions = [
#       {
#           "breed": (
#               BREEDS[int(idx)] if int(idx) < len(BREEDS) else f"Class {idx}"
#           ),
#           "raw_class": (
#               CLASSES[int(idx)] if int(idx) < len(CLASSES) else f"class_{idx}"
#           ),
#           "confidence": float(probs[int(idx)]),
#       }
#       for idx in top_indices
#   ]

#   elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
#   return {
#       "model": name,
#       "predicted_breed": top_predictions[0]["breed"],
#       "confidence": top_predictions[0]["confidence"],
#       "top_3": top_predictions,
#       "inference_time_ms": elapsed_ms,
#   }






# # import io
# # import time
# # from fastapi import FastAPI, File, Form, HTTPException, UploadFile
# # import numpy as np
# # from PIL import Image
# # import tensorflow as tf

# # from config import BREEDS, CLASSES, IMG_SIZE, MODELS_DIR, PREPROCESS_MAP, get_available_models

# # app = FastAPI(
# #     title="Dog Breed Classification API",
# #     description="API لتصنيف فصائل الكلاب مع دعم اختيار الموديل",
# #     version="1.0.0",
# # )

# # _loaded_models: dict[str, tf.keras.Model] = {}


# # def get_model_instance(model_name: str) -> tuple[str, tf.keras.Model]:
# #   name = model_name.lower().strip()
# #   model_path = MODELS_DIR / f"{name}.keras"
# #   if not model_path.exists():
# #     raise HTTPException(
# #         status_code=404,
# #         detail=f"الموديل '{name}' غير موجود في {model_path}",
# #     )
# #   if name not in _loaded_models:
# #     _loaded_models[name] = tf.keras.models.load_model(
# #         model_path, compile=False
# #     )
# #   return name, _loaded_models[name]


# # @app.get("/health")
# # def health():
# #   return {"status": "ok", "models_count": len(get_available_models())}


# # @app.get("/models")
# # def list_models():
# #   available = get_available_models()
# #   return {
# #       "models": available,
# #       "breeds": BREEDS,
# #   }


# # @app.post("/predict")
# # async def predict(
# #     file: UploadFile = File(...),
# #     model_name: str = Form("mobilenetv2"),
# # ):
# #   t0 = time.perf_counter()
# #   name, model = get_model_instance(model_name)

# #   raw_bytes = await file.read()
# #   try:
# #     img = (
# #         Image.open(io.BytesIO(raw_bytes))
# #         .convert("RGB")
# #         .resize((IMG_SIZE, IMG_SIZE))
# #     )
# #   except Exception:
# #     raise HTTPException(
# #         status_code=400, detail="ملف الصورة غير صالح  "
# #     )

# #   arr = np.asarray(img, dtype=np.float32)[None, ...]
# #   preprocess_fn = PREPROCESS_MAP.get(name, lambda x: x)
# #   x = tf.cast(preprocess_fn(arr), tf.float32)

# #   probs = model.predict(x, verbose=0)[0]
# #   top_k = min(3, len(probs))
# #   top_indices = np.argsort(probs)[::-1][:top_k]

# #   top_predictions = [
# #       {
# #           "breed": BREEDS[int(idx)] if int(idx) < len(BREEDS) else f"Class {idx}",
# #           "raw_class": CLASSES[int(idx)] if int(idx) < len(CLASSES) else f"class_{idx}",
# #           "confidence": float(probs[int(idx)]),
# #       }
# #       for idx in top_indices
# #   ]

# #   elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
# #   return {
# #       "model": name,
# #       "predicted_breed": top_predictions[0]["breed"],
# #       "confidence": top_predictions[0]["confidence"],
# #       "top_3": top_predictions,
# #       "inference_time_ms": elapsed_ms,
# #   }



# # # import io
# # # import os
# # # import json
# # # import time
# # # import numpy as np
# # # from PIL import Image
# # # from fastapi import FastAPI, File, UploadFile, Form, HTTPException
# # # import tensorflow as tf

# # # from tensorflow.keras.applications import vgg16, resnet50, mobilenet_v2, efficientnet, densenet

# # # IMG_SIZE = 224
# # # DRIVE = os.environ.get("DOGS_DRIVE", "/content/drive/MyDrive/dogs")
# # # MODELS_DIR = f"{DRIVE}/models"
# # # CLASSES_PATH = f"{DRIVE}/classes.json"

# # # with open(CLASSES_PATH, encoding="utf-8") as f:
# # #     CLASSES = json.load(f)
# # # BREEDS = [c.split("-", 1)[1].replace("_", " ") for c in CLASSES]

# # # PREPROCESS_MAP = {
# # #     "vgg16": vgg16.preprocess_input,
# # #     "resnet50": resnet50.preprocess_input,
# # #     "mobilenetv2": mobilenet_v2.preprocess_input,
# # #     "efficientnetb0": efficientnet.preprocess_input,
# # #     "densenet121": densenet.preprocess_input,
# # # }

# # # loaded_models = {}

# # # def get_model(model_name: str):
# # #     name = model_name.lower().strip()
# # #     model_path = os.path.join(MODELS_DIR, f"{name}.keras")
# # #     if not os.path.exists(model_path):
# # #         raise HTTPException(status_code=404, detail=f"Model '{name}' not found in {MODELS_DIR}")
# # #     if name not in loaded_models:
# # #         loaded_models[name] = tf.keras.models.load_model(model_path, compile=False)
# # #     return name, loaded_models[name]

# # # app = FastAPI(title="Dog Breed Classification API")

# # # @app.get("/models")
# # # def list_models():
# # #     available = []
# # #     if os.path.exists(MODELS_DIR):
# # #         for fn in sorted(os.listdir(MODELS_DIR)):
# # #             if fn.endswith(".keras"):
# # #                 available.append(fn[:-6])
# # #     return {"models": available, "breeds": BREEDS}

# # # @app.post("/predict")
# # # async def predict(file: UploadFile = File(...), model_name: str = Form("mobilenetv2")):
# # #     t0 = time.time()
# # #     name, model = get_model(model_name)

# # #     raw_bytes = await file.read()
# # #     try:
# # #         img = Image.open(io.BytesIO(raw_bytes)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
# # #     except Exception:
# # #         raise HTTPException(status_code=400, detail="Failed to read the uploaded image")

# # #     arr = np.asarray(img, dtype=np.float32)[None, ...]
# # #     preprocess_fn = PREPROCESS_MAP.get(name, lambda x: x)
# # #     x = tf.cast(preprocess_fn(arr), tf.float32)

# # #     probs = model.predict(x, verbose=0)[0]
# # #     top_indices = np.argsort(probs)[::-1][:3]

# # #     predictions = [
# # #         {
# # #             "breed": BREEDS[int(idx)],
# # #             "class_raw": CLASSES[int(idx)],
# # #             "confidence": float(probs[int(idx)]),
# # #         }
# # #         for idx in top_indices
# # #     ]

# # #     return {
# # #         "model": name,
# # #         "predicted_breed": predictions[0]["breed"],
# # #         "confidence": predictions[0]["confidence"],
# # #         "top_3": predictions,
# # #         "inference_time_ms": round((time.time() - t0) * 1000, 2),
# # #     }