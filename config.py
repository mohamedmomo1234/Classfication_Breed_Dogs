import json
import os
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.applications import (
    densenet,
    efficientnet,
    mobilenet_v2,
    resnet50,
    vgg16,
)

IMG_SIZE = 224


def _resolve_drive_dogs_dir() -> Path:
  # 1. DOGS_DRIVE_DIR
  env_dir = os.environ.get("DOGS_DRIVE_DIR")
  if env_dir:
    return Path(env_dir)

  # 2. Google Drive for Desktop on Windows
  candidates = [
      Path(r"G:\My Drive\dogs"),
      Path(r"G:\MyDrive\dogs"),
      Path.home() / "Google Drive" / "My Drive" / "dogs",
      Path.home() / "My Drive" / "dogs",
  ]
  for p in candidates:
    if p.exists():
      return p

  # 3. ( Google Drive Desktop)
  return Path(r"G:\My Drive\dogs")


def _resolve_tflite_dir(drive_dogs_dir: Path) -> Path:
  env_tflite = os.environ.get("TFLITE_DIR")
  if env_tflite:
    return Path(env_tflite)

  local_candidates = [
      drive_dogs_dir / "models_tflite",
      Path(__file__).resolve().parent / "models_tflite",
  ]
  for p in local_candidates:
    if p.exists():
      return p

  return drive_dogs_dir / "models_tflite"


DRIVE_DOGS_DIR = _resolve_drive_dogs_dir()
MODELS_DIR = DRIVE_DOGS_DIR / "models"
TFLITE_DIR = _resolve_tflite_dir(DRIVE_DOGS_DIR)
RESULTS_DIR = DRIVE_DOGS_DIR / "results"
SPLITS_DIR = DRIVE_DOGS_DIR / "splits"
CLASSES_PATH = DRIVE_DOGS_DIR / "classes.json"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
TFLITE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PREPROCESS_MAP = {
    "vgg16": vgg16.preprocess_input,
    "resnet50": resnet50.preprocess_input,
    "mobilenetv2": mobilenet_v2.preprocess_input,
    "efficientnetb0": efficientnet.preprocess_input,
    "densenet121": densenet.preprocess_input,
    "mlp_baseline": lambda x: x / 255.0,
    "cnn_baseline": lambda x: x / 255.0,
}


def load_breeds() -> tuple[list[str], list[str]]:
  if CLASSES_PATH.exists():
    with open(CLASSES_PATH, encoding="utf-8") as f:
      classes = json.load(f)
    breeds = [
        c.split("-", 1)[1].replace("_", " ") if "-" in c else c.replace("_", " ")
        for c in classes
    ]
    return classes, breeds
  fallback = [f"class_{i}" for i in range(10)]
  return fallback, fallback


def save_trained_model(model: tf.keras.Model, model_name: str) -> Path:
  """حفظ الموديل بصيغة .keras مباشرة داخل مجلد models على Google Drive"""
  clean_name = model_name.lower().strip()
  target_path = MODELS_DIR / f"{clean_name}.keras"
  model.save(target_path)
  print(f" saved model on drive: {target_path}")
  return target_path


def get_available_models() -> list[str]:
  """retrieve list of available TFLite models in TFLITE_DIR"""
  if not TFLITE_DIR.exists():
    return []
  return [p.stem.lower() for p in sorted(TFLITE_DIR.glob("*.tflite"))]


CLASSES, BREEDS = load_breeds()



# import json
# import os
# from pathlib import Path
# import tensorflow as tf
# from tensorflow.keras.applications import (
#     densenet,
#     efficientnet,
#     mobilenet_v2,
#     resnet50,
#     vgg16,
# )

# IMG_SIZE = 224


# def _resolve_drive_dogs_dir() -> Path:
#   # 1. DOGS_DRIVE_DIR
#   env_dir = os.environ.get("DOGS_DRIVE_DIR")
#   if env_dir:
#     return Path(env_dir)

#   # 2. Google Drive for Desktop on Windows
#   candidates = [
#       Path(r"G:\My Drive\dogs"),
#       Path(r"G:\MyDrive\dogs"),
#       Path.home() / "Google Drive" / "My Drive" / "dogs",
#       Path.home() / "My Drive" / "dogs",
#   ]
#   for p in candidates:
#     if p.exists():
#       return p

#   # 3. ( Google Drive Desktop)
#   return Path(r"G:\My Drive\dogs")


# DRIVE_DOGS_DIR = _resolve_drive_dogs_dir()
# MODELS_DIR = DRIVE_DOGS_DIR / "models"
# RESULTS_DIR = DRIVE_DOGS_DIR / "results"
# SPLITS_DIR = DRIVE_DOGS_DIR / "splits"
# CLASSES_PATH = DRIVE_DOGS_DIR / "classes.json"

# MODELS_DIR.mkdir(parents=True, exist_ok=True)
# RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# PREPROCESS_MAP = {
#     "vgg16": vgg16.preprocess_input,
#     "resnet50": resnet50.preprocess_input,
#     "mobilenetv2": mobilenet_v2.preprocess_input,
#     "efficientnetb0": efficientnet.preprocess_input,
#     "densenet121": densenet.preprocess_input,
#     "mlp_baseline": lambda x: x / 255.0,
#     "cnn_baseline": lambda x: x / 255.0,
# }


# def load_breeds() -> tuple[list[str], list[str]]:
#   if CLASSES_PATH.exists():
#     with open(CLASSES_PATH, encoding="utf-8") as f:
#       classes = json.load(f)
#     breeds = [
#         c.split("-", 1)[1].replace("_", " ") if "-" in c else c.replace("_", " ")
#         for c in classes
#     ]
#     return classes, breeds
#   fallback = [f"class_{i}" for i in range(10)]
#   return fallback, fallback


# def save_trained_model(model: tf.keras.Model, model_name: str) -> Path:
#   """حفظ الموديل بصيغة .keras مباشرة داخل مجلد models على Google Drive"""
#   clean_name = model_name.lower().strip()
#   target_path = MODELS_DIR / f"{clean_name}.keras"
#   model.save(target_path)
#   print(f" saved model on drive: {target_path}")
#   return target_path


# def get_available_models() -> list[str]:
#   """ retrieve list of available models in the models directory """
#   if not MODELS_DIR.exists():
#     return []
#   return [p.stem.lower() for p in sorted(MODELS_DIR.glob("*.keras"))]


# CLASSES, BREEDS = load_breeds()



# import json
# import os
# from pathlib import Path
# import tensorflow as tf
# from tensorflow.keras.applications import (
#     densenet,
#     efficientnet,
#     mobilenet_v2,
#     resnet50,
#     vgg16,
# )

# IMG_SIZE = 224

# # عدّل المسار الافتراضي حسب مكان مجلد dogs على جهازك
# DEFAULT_DATA_DIR = Path(
#     os.environ.get("DOGS_DATA_DIR", r"D:\dog_breed_project\dogs")
# )
# MODELS_DIR = DEFAULT_DATA_DIR / "models"
# RESULTS_DIR = DEFAULT_DATA_DIR / "results"
# CLASSES_PATH = DEFAULT_DATA_DIR / "classes.json"

# MODELS_DIR.mkdir(parents=True, exist_ok=True)
# RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# PREPROCESS_MAP = {
#     "vgg16": vgg16.preprocess_input,
#     "resnet50": resnet50.preprocess_input,
#     "mobilenetv2": mobilenet_v2.preprocess_input,
#     "efficientnetb0": efficientnet.preprocess_input,
#     "densenet121": densenet.preprocess_input,
#     "mlp_baseline": lambda x: x / 255.0,
#     "cnn_baseline": lambda x: x / 255.0,
# }


# def load_breeds() -> tuple[list[str], list[str]]:
#   if CLASSES_PATH.exists():
#     with open(CLASSES_PATH, encoding="utf-8") as f:
#       classes = json.load(f)
#     breeds = [
#         c.split("-", 1)[1].replace("_", " ") if "-" in c else c.replace("_", " ")
#         for c in classes
#     ]
#     return classes, breeds
#   fallback = [f"class_{i}" for i in range(10)]
#   return fallback, fallback


# def save_trained_model(model: tf.keras.Model, model_name: str) -> Path:
#   """حفظ الموديل بصيغة .keras داخل مجلد models"""
#   clean_name = model_name.lower().strip()
#   target_path = MODELS_DIR / f"{clean_name}.keras"
#   model.save(target_path)
#   return target_path


# def get_available_models() -> list[str]:
#   """إرجاع أسماء الموديلات الجاهزة للحفظ/الاختيار"""
#   found = []
#   if MODELS_DIR.exists():
#     for p in sorted(MODELS_DIR.glob("*.keras")):
#       found.append(p.stem.lower())
#   return found


# CLASSES, BREEDS = load_breeds()