import io
import av
from PIL import Image
import requests
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

st.set_page_config(page_title="Dog Breed Classifier", layout="wide")

st.sidebar.header(" Setting operations")
api_url = st.sidebar.text_input("link FastAPI", "http://127.0.0.1:8000").rstrip("/")

default_models = [
    "mobilenetv2",
    "efficientnetb0",
    "densenet121",
    "resnet50",
    "vgg16",
    "cnn_baseline",
    "mlp_baseline",
]

available_models = default_models
try:
  res = requests.get(f"{api_url}/models", timeout=3)
  if res.status_code == 200 and res.json().get("models"):
    available_models = res.json()["models"]
except Exception:
  st.sidebar.warning(" Unable to connect to FastAPI; please ensure uvicorn is running.")

selected_model = st.sidebar.selectbox(" Select Model", available_models)
auto_live_predict = st.sidebar.checkbox("Automatic Classification During Live Camera", value=False)

st.title(" (Dog Breed Classification)")
st.caption(" Select the model from the sidebar and try uploading an image or activating the live camera.")


def call_predict_api(pil_img: Image.Image) -> dict:
  buf = io.BytesIO()
  pil_img.convert("RGB").save(buf, format="PNG")
  buf.seek(0)
  files = {"file": ("frame.png", buf.getvalue(), "image/png")}
  data = {"model_name": selected_model}
  resp = requests.post(f"{api_url}/predict", files=files, data=data, timeout=50)
  resp.raise_for_status()
  return resp.json()
                                                     

def render_result(result: dict):
  st.success(
      f"Predicted Breed: **{result['predicted_breed']}** "
      f"({result['confidence'] * 100:.2f}%)"
  )
  st.caption(
      f"Model: `{result['model']}` | Inference Time: `{result['inference_time_ms']} ms`"
  )
  st.markdown("**Top Predictions:**")
  for item in result.get("top_3", []):
    pct = item["confidence"] * 100
    st.write(f"- **{item['breed']}**: {pct:.2f}%")
    st.progress(min(max(float(item["confidence"]), 0.0), 1.0))


tab_upload, tab_camera = st.tabs([" Upload Image", "Live Camera"])

with tab_upload:
  uploaded_file = st.file_uploader(
      "Choose a Dog Image", type=["jpg", "jpeg", "png", "webp"]
  )
  if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns([1, 1])
    with col1:
      st.image(image, caption="Uploaded Image", use_container_width=True)
    with col2:
      if st.button(" Classify Image", type="primary", use_container_width=True):
        with st.spinner("Sending image to model..."):
          try:
            out = call_predict_api(image)
            render_result(out)
          except Exception as e:
            st.error(f" Error during classification: {e}")

with tab_camera:
  st.subheader("Live Camera")
  latest_frame = {"pil": None, "label": None}

  class LiveCameraProcessor(VideoProcessorBase):
    def __init__(self):
      self.frame_count = 0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
      img_rgb = frame.to_ndarray(format="rgb24")
      pil_frame = Image.fromarray(img_rgb)
      latest_frame["pil"] = pil_frame

      self.frame_count += 1
      if auto_live_predict and self.frame_count % 25 == 0:
        try:
          res = call_predict_api(pil_frame)
          latest_frame["label"] = (
              f"{res['predicted_breed']} ({res['confidence']*100:.1f}%)"
          )
        except Exception:
          pass
      return frame

  ctx = webrtc_streamer(
      key="dog-breed-live-camera",
      video_processor_factory=LiveCameraProcessor,
      media_stream_constraints={"video": True, "audio": False},
      async_processing=True,
  )

  col_a, col_b = st.columns([1, 1])
  with col_a:
    if st.button(" Classify Current Frame", type="primary"):
      if latest_frame["pil"] is not None:
        with st.spinner(" classify frame..."):
          try:
            out = call_predict_api(latest_frame["pil"])
            render_result(out)
          except Exception as e:
            st.error(f" Error during classification: {e}")
      else:
        st.info("Activate the camera first and wait for the image to appear.")

  with col_b:
    if auto_live_predict and latest_frame["label"]:
      st.info(f"آخر قراءة تلقائية: **{latest_frame['label']}**")

  st.divider()
  st.caption("alternative way to capture a single image ( not work WebRTC):")
  snapshot = st.camera_input("Capture Image")
  if snapshot is not None:
    snap_img = Image.open(snapshot).convert("RGB")
    try:
      out = call_predict_api(snap_img)
      render_result(out)
    except Exception as e:
      st.error(f"Error during classification: {e}")




# import io
# import time
# import requests
# import numpy as np
# from PIL import Image
# import streamlit as st

# API_URL = st.sidebar.text_input("FastAPI URL", "http://127.0.0.1:8000")

# st.set_page_config(page_title="Dog Breed Classifier", layout="wide")
# st.title(" Clssification Dogs (Dog Breed Classification)")

# # list models from FastAPI
# models_list = ["vgg16", "resnet50", "mobilenetv2", "efficientnetb0", "densenet121"]
# try:
#     resp = requests.get(f"{API_URL}/models", timeout=3)
#     if resp.status_code == 200 and resp.json().get("models"):
#         models_list = resp.json()["models"]
# except Exception:
#     pass

# selected_model = st.sidebar.selectbox("اختر الموديل", models_list)
# mode = st.radio("طريقة إدخال الصورة", ["رفع صورة", "كاميرا حية"], horizontal=True)

# def run_prediction(pil_img: Image.Image):
#     buf = io.BytesIO()
#     pil_img.save(buf, format="PNG")
#     buf.seek(0)
#     files = {"file": ("image.png", buf.getvalue(), "image/png")}
#     data = {"model_name": selected_model}
#     r = requests.post(f"{API_URL}/predict", files=files, data=data, timeout=30)
#     r.raise_for_status()
#     return r.json()

# if mode == " Upload Image":
#     uploaded = st.file_uploader("اختر صورة", type=["jpg", "jpeg", "png"])
#     if uploaded is not None:
#         img = Image.open(uploaded).convert("RGB")
#         col1, col2 = st.columns(2)
#         with col1:
#             st.image(img, caption=" Selected Image", use_container_width=True)
#         with col2:
#             if st.button(" Classify Image", type="primary"):
#                 with st.spinner(" loading Classification..."):
#                     res = run_prediction(img)
#                 st.success(f" Predicted Breed: **{res['predicted_breed']}** ({res['confidence']*100:.2f}%)")
#                 st.caption(f"Model: {res['model']} | Inference Time: {res['inference_time_ms']} ms")
#                 for item in res["top_3"]:
#                     st.write(f"- {item['breed']}: `{item['confidence']*100:.2f}%`")

# else:
#     st.subheader("Live Camera")
#     try:
#         from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
#         import av

#         last_frame_holder = {"img": None}

#         class BreedVideoProcessor(VideoProcessorBase):
#             def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
#                 img_rgb = frame.to_ndarray(format="rgb24")
#                 last_frame_holder["img"] = Image.fromarray(img_rgb)
#                 return frame

#         webrtc_streamer(
#             key="live-dog-cam",
#             video_processor_factory=BreedVideoProcessor,
#             media_stream_constraints={"video": True, "audio": False},
#         )

#         if st.button("Capture and Classify Current Frame", type="primary"):
#             if last_frame_holder["img"] is not None:
#                 res = run_prediction(last_frame_holder["img"])
#                 st.success(f"Predicted Breed: **{res['predicted_breed']}** ({res['confidence']*100:.2f}%)")
#                 for item in res["top_3"]:
#                     st.write(f"- {item['breed']}: `{item['confidence']*100:.2f}%`")
#             else:
#                 st.warning("Please turn on the camera first, then click the classify button.")
#     except ImportError:
#         cam_file = st.camera_input("Capture Image with Camera")
#         if cam_file is not None:
#             img = Image.open(cam_file).convert("RGB")
#             st.image(img, caption="Captured Image", use_container_width=True)
#             res = run_prediction(img)
#             st.success(f"Predicted Breed: **{res['predicted_breed']}** ({res['confidence']*100:.2f}%)")
#             for item in res["top_3"]:
#                 st.write(f"- {item['breed']}: `{item['confidence']*100:.2f}%`")