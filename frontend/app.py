import streamlit as st
import requests
import json
import pandas as pd

BACKEND_URL = "http://localhost:8000"

@st.cache_data(ttl=200)  
def check_backend():
    try:
        response = requests.get(
            f"{BACKEND_URL}/health",
            timeout=3
        )
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None

st.set_page_config(
    page_title="Teachable Machine",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Teachable Machine")
st.caption("Upload your images, train the model, and make predictions!")

health = check_backend()
if health is None:
    st.error("❌ Backend is not connected! Please verify that your FastAPI server is running.")
    st.stop()
else:
    model_dot = "🟢" if health["model_ready"] else "🔴"
    st.markdown(
        f"""
        <div style='
            position: fixed;
            top: 60px;
            right: 30px;
            background: rgba(0, 0, 0, 0.4);
            border: 1px solid rgba(255,255,255,0.1);
            padding: 8px 16px;
            border-radius: 20px;
            font-size: 13px;
            line-height: 2;
            z-index: 9999;
            text-align: right;
        '>
            🟢 Backend Connected <br>
            {model_dot} Model Ready
        </div>
        """,
        unsafe_allow_html=True
    )

st.divider()

if "trained" not in st.session_state:
    st.session_state.trained = False

if "num_classes" not in st.session_state:
    st.session_state.num_classes = 2

if "uploaded_classes" not in st.session_state:
    st.session_state.uploaded_classes = set()
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
if "show_history" not in st.session_state:
    st.session_state.show_history = False



st.header("📁 Step 1 — Dataset Upload")

def upload_class_data(class_name, files):
    if not class_name:
        st.error("Please enter a class name!")
        return False
    if not files:
        st.error("Please select images first!")
        return False

    with st.spinner(f"Uploading {class_name}..."):
        try:
            file_payload = [("files", (f.name, f.read(), f.type)) for f in files]
            # Seek back after read
            for f in files:
                f.seek(0)

            response = requests.post(
                f"{BACKEND_URL}/upload-sample",
                data={"class_name": class_name},
                files=file_payload,
                timeout=30
            )

            if response.status_code == 200:
                result = response.json()
                st.success(f"✅ {result.get('message', 'Upload successful!')}")

                # ── Image Preview Grid
                st.markdown(f"**📁 {class_name.upper()} — Preview:**")
                preview_cols = st.columns(min(len(files), 4))
                for idx, f in enumerate(files):
                    f.seek(0)
                    with preview_cols[idx % 4]:
                         st.image(
                        f,
                        caption=f.name[:10],
                        width=120        # ← fixed small size
                        )
                return True
            else:
                st.error(f"Backend Issue: Code {response.status_code}")
                return False

        except requests.exceptions.RequestException:
            st.error("❌ Cannot connect to backend!")
            return False

num_columns_per_row = 3

for i in range(0, st.session_state.num_classes, num_columns_per_row):
    batch_size = min(num_columns_per_row, st.session_state.num_classes - i)
    cols = st.columns(num_columns_per_row)

    for j in range(batch_size):
        class_idx = i + j
        with cols[j]:
            st.markdown(f"### Class {class_idx + 1}")
            class_name = st.text_input(
                f"Class {class_idx + 1} Name",
                placeholder=f"e.g. class_{class_idx + 1}",
                key=f"cls_{class_idx}"
            )
            files = st.file_uploader(
                f"Class {class_idx + 1} Images",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key=f"uploader_{class_idx}"
            )
            if st.button(f"⬆️ Upload Class {class_idx + 1}", width="stretch", key=f"btn_{class_idx}"):
                if upload_class_data(class_name, files):
                    st.session_state.uploaded_classes.add(class_name.strip().lower())

st.write("")
btn_col1, btn_col2, _ = st.columns([1, 1, 4])

with btn_col1:
    if st.button("➕ Add New Class", type="secondary", width="stretch"):
        st.session_state.num_classes += 1
        st.rerun()

with btn_col2:
    if st.session_state.num_classes > 2:
        if st.button("➖ Remove Last Class", type="secondary", width="stretch"):
            st.session_state.num_classes -= 1
            st.rerun()


st.divider()
st.header("📊 Dataset Statistics")

try:
    stats_response = requests.get(f"{BACKEND_URL}/dataset-stats", timeout=5)
    if stats_response.status_code == 200:
        stats = stats_response.json()

        if not stats["classes"]:
            st.info("⚠️ No images have been uploaded yet!")
        else:
            col_cls, col_img, col_bar, col_status = st.columns([2, 1, 3, 1])
            col_cls.markdown("**Class**")
            col_img.markdown("**Images**")
            col_bar.markdown("**Progress**")
            col_status.markdown("**Status**")
            st.divider()

            for cls in stats["classes"]:
                col_cls, col_img, col_bar, col_status = st.columns([2, 1, 3, 1])
                col_cls.write(f"🏷️ **{cls['class_name'].upper()}**")
                col_img.write(f"{cls['image_count']}")
                progress_val = min(cls['image_count'] * 10, 100)
                col_bar.progress(progress_val)
                if cls["status"] == "ready":
                    col_status.success("✅ Ready")
                else:
                    col_status.warning("⚠️ Low")

            st.divider()
            total_col, _, _ = st.columns([2, 2, 2])
            total_col.metric(label="📦 Total Images", value=stats["total_images"])

            low_classes = [c["class_name"] for c in stats["classes"] if c["status"] == "low"]
            if low_classes:
                st.warning(f"⚠️ **{', '.join(low_classes).upper()}** contains too few images! Please add 5+ images.")

except requests.exceptions.RequestException:
    st.error("❌ Failed to load dataset statistics!")


st.divider()
st.header("🧠 Step 2 — Train Model")

if len(st.session_state.uploaded_classes) < 2:
    st.info("⚠️ Please upload images for at least 2 different classes!")
else:
    classes_list = [c.upper() for c in st.session_state.uploaded_classes]
    st.success(f"✅ Ready classes: {', '.join(classes_list)}")

    if st.button("🚀 Train Model", type="primary", width="stretch"):
        log_box = st.empty()
        logs = []

        with st.spinner("Training in progress... please wait!"):
            try:
                with requests.post(
                    f"{BACKEND_URL}/train",
                    stream=True,
                    timeout=120
                ) as response:

                    for line in response.iter_lines():
                        if line:
                            decoded = line.decode("utf-8")
                            if decoded.startswith("data: "):
                                message = decoded[6:]

                                if message.startswith("DONE:"):
                                    result = json.loads(message[5:])
                                    st.session_state.trained = True
                                    st.session_state.train_result = result
                                else:
                                    log_box.info(message)

            except requests.exceptions.RequestException:
                st.error("❌ Training failed! Connection lost.")

        if st.session_state.trained:
            result = st.session_state.get("train_result", {})
            st.success(f"✅ {result.get('message', 'Done!')}")
            st.toast("Model Training Complete! 🎉")
            st.info(
                f"📊 Total: {result.get('total_images', 0)} images | "
                f"Classes: {', '.join(result.get('classes', []))}"
            )
            # Download Button
            try:
                model_response = requests.get(
                    f"{BACKEND_URL}/download-model",
                    timeout=10
                )
                if model_response.status_code == 200:
                    st.download_button(
                        label="⬇️ Download Model",
                        data=model_response.content,
                        file_name="teachable_machine_model.pkl",
                        mime="application/octet-stream",
                        type="secondary"
                    )
            except requests.exceptions.RequestException:
                st.error("❌ Download failed!")


if st.session_state.trained:
    st.divider()
    st.header("🔍 Step 3 — Predict")
    # Download button hamesha available
    try:
        model_resp = requests.get(
            f"{BACKEND_URL}/download-model",
            timeout=10
        )
        if model_resp.status_code == 200:
            st.download_button(
                label="⬇️ Download Trained Model",
                data=model_resp.content,
                file_name="teachable_machine_model.pkl",
                mime="application/octet-stream"
            )
    except:
        pass

    # Tabs — File Upload ya Webcam
    tab1, tab2 = st.tabs(["📁 Upload Image", "📸 Webcam"])

    # ═══ TAB 1: Upload Image ═══
    with tab1:
        predict_file = st.file_uploader(
            "Upload test image",
            type=["jpg", "jpeg", "png"],
            key="predictor"
        )

        if predict_file:
            col_img, col_res = st.columns(2)

            with col_img:
                st.image(predict_file, caption="Uploaded Image", width=250)

            if st.button("🎯 Predict!", type="primary", width="stretch"):
                with st.spinner("Processing prediction..."):
                    try:
                        predict_file.seek(0)
                        response = requests.post(
                            f"{BACKEND_URL}/predict",
                            files={"file": (
                                predict_file.name,
                                predict_file.read(),
                                predict_file.type
                            )},
                            timeout=20
                        )

                        if response.status_code == 200:
                            result = response.json()
                            if "error" in result:
                                st.error(result["error"])
                            else:
                                with col_res:
                                    st.metric(
                                        label="🏆 Prediction",
                                        value=str(result["top_class"]).upper()
                                    )
                                    st.metric(
                                        label="📈 Confidence",
                                        value=f"{result['top_score']}%"
                                    )
                                    st.session_state.prediction_history.append({
                                    "#": len(st.session_state.prediction_history) + 1,
                                    "Image": predict_file.name,
                                    "Prediction": result["top_class"].upper(),
                                    "Confidence": f"{result['top_score']}%"
                                    })

                                st.subheader("📊 Confidence Breakdown")
                                for cls, score in result.get("confidence", {}).items():
                                    st.write(f"**{cls.upper()}**")
                                    try:
                                        st.progress(int(float(score)))
                                    except ValueError:
                                        st.progress(0)
                                    st.caption(f"{score}%")
                        else:
                            st.error("Invalid response from backend.")
                    except requests.exceptions.RequestException:
                        st.error("❌ Prediction failed!")

    # ═══ TAB 2: Webcam ═══
    with tab2:
        st.info("📸 Camera se photo lo aur predict karo!")

        # Webcam input
        camera_image = st.camera_input("Camera")

        if camera_image:
            col_cam, col_cam_res = st.columns(2)

            with col_cam:
                st.image(
                    camera_image,
                    caption="Captured Image",
                    width=250
                )

            if st.button(
                "🎯 Predict from Camera!",
                type="primary",
                width="stretch",
                key="cam_predict"
            ):
                with st.spinner("Processing..."):
                    try:
                        camera_image.seek(0)
                        response = requests.post(
                            f"{BACKEND_URL}/predict",
                            files={"file": (
                                "webcam.jpg",
                                camera_image.read(),
                                "image/jpeg"
                            )},
                            timeout=20
                        )

                        if response.status_code == 200:
                            result = response.json()
                            if "error" in result:
                                st.error(result["error"])
                            else:
                                with col_cam_res:
                                    st.metric(
                                        label="🏆 Prediction",
                                        value=str(result["top_class"]).upper()
                                    )
                                    st.metric(
                                        label="📈 Confidence",
                                        value=f"{result['top_score']}%"
                                    )
                                    st.session_state.prediction_history.append({
                                    "#": len(st.session_state.prediction_history) + 1,
                                    "Image": "webcam.jpg",
                                    "Prediction": result["top_class"].upper(),
                                    "Confidence": f"{result['top_score']}%"
                                    })

                                st.subheader("📊 Confidence Breakdown")
                                for cls, score in result.get("confidence", {}).items():
                                    st.write(f"**{cls.upper()}**")
                                    try:
                                        st.progress(int(float(score)))
                                    except ValueError:
                                        st.progress(0)
                                    st.caption(f"{score}%")
                        else:
                            st.error("Invalid response from backend.")
                    except requests.exceptions.RequestException:
                        st.error("❌ Prediction failed!")

    if st.session_state.prediction_history:
        st.divider()

        col_btn, col_clear = st.columns([2, 1])

        with col_btn:
            # Toggle button
            btn_label = (
                "🙈 Hide History"
                if st.session_state.show_history
                else "🕐 Show History"
            )
            if st.button(btn_label, type="secondary"):
                st.session_state.show_history = not st.session_state.show_history
                st.rerun()

        with col_clear:
            if st.session_state.show_history:
                if st.button("🗑️ Clear History", type="secondary"):
                    st.session_state.prediction_history = []
                    st.session_state.show_history = False
                    st.rerun()

        if st.session_state.show_history:
            df = pd.DataFrame(st.session_state.prediction_history)
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )