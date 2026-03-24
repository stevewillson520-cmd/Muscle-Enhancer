import io
from PIL import Image
import streamlit as st
import torch
from diffusers import StableDiffusionImg2ImgPipeline
from langdetect import detect, DetectorFactory
from deep_translator import GoogleTranslator

DetectorFactory.seed = 0

st.set_page_config(
    page_title="Muscle Enhancer App",
    page_icon="💪",
    layout="wide"
)

st.title("💪 Muscle Enhancer / Physique Editor")
st.caption("Realistic physique-focused editing while preserving face and background as much as possible.")

def translate_to_english(prompt: str) -> str:
    prompt = (prompt or "").strip()
    if not prompt:
        return prompt
    try:
        lang = detect(prompt)
        if lang != "en":
            return GoogleTranslator(source="auto", target="en").translate(prompt)
    except Exception:
        return prompt
    return prompt

def resize_for_model(img: Image.Image, max_side: int = 1024) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    scale = min(max_side / w, max_side / h, 1.0)
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return img.resize(new_size, Image.LANCZOS)

@st.cache_resource
def load_pipe():
    model_id = "runwayml/stable-diffusion-v1-5"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype
    )

    if torch.cuda.is_available():
        pipe = pipe.to("cuda")
        pipe.enable_attention_slicing()
    else:
        pipe = pipe.to("cpu")

    return pipe

def run_edit(pipe, input_img, prompt, strength, steps, guidance):
    prompt_en = translate_to_english(prompt)

    negative_prompt = (
        "deformed body, extra limbs, bad anatomy, blurry, low quality, low detail, "
        "uncanny, cartoon, illustration, watermark, text, overprocessed, fake skin, "
        "distorted face, changed identity"
    )

    image = resize_for_model(input_img, max_side=1024)

    if torch.cuda.is_available():
        generator = torch.Generator(device="cuda").manual_seed(42)
    else:
        generator = torch.Generator().manual_seed(42)

    result = pipe(
        prompt=prompt_en,
        negative_prompt=negative_prompt,
        image=image,
        strength=strength,
        guidance_scale=guidance,
        num_inference_steps=steps,
        generator=generator
    )

    return result.images[0], prompt_en

st.sidebar.header("Settings")
strength = st.sidebar.slider("Edit strength", 0.10, 0.80, 0.28, 0.01)
steps = st.sidebar.slider("Inference steps", 10, 50, 25, 1)
guidance = st.sidebar.slider("Prompt guidance", 1.0, 12.0, 7.5, 0.1)

st.sidebar.markdown("### Prompt ideas")
st.sidebar.code(
    "realistic bodybuilding physique, broader shoulders, more defined chest, strong arms, natural skin texture, preserve face, preserve background, photorealistic"
)

uploaded = st.file_uploader(
    "Upload image (max 100MB)",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=False
)

prompt = st.text_area(
    "Enter prompt in Urdu, Roman Urdu, English, or any language",
    value="realistic bodybuilding physique, broader shoulders, more defined chest, strong arms, natural skin texture, preserve face, preserve background, photorealistic",
    height=120
)

col1, col2 = st.columns(2)
with col1:
    preview = st.empty()
with col2:
    output_area = st.empty()

if uploaded is not None:
    file_bytes = uploaded.getvalue()

    if len(file_bytes) > 100 * 1024 * 1024:
        st.error("File is larger than 100MB. Please upload a smaller image.")
        st.stop()

    input_image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    preview.image(input_image, caption="Uploaded Image", use_container_width=True)

    if st.button("Enhance Physique"):
        with st.spinner("Processing..."):
            try:
                pipe = load_pipe()
                out_img, prompt_en = run_edit(pipe, input_image, prompt, strength, steps, guidance)

                output_area.image(
                    out_img,
                    caption=f"Enhanced Output | English prompt: {prompt_en}",
                    use_container_width=True
                )

                buf = io.BytesIO()
                out_img.save(buf, format="PNG")
                buf.seek(0)

                st.download_button(
                    label="Download Result",
                    data=buf,
                    file_name="muscle_enhanced.png",
                    mime="image/png"
                )
            except Exception as e:
                st.error(f"Error: {e}")
else:
    st.info("Upload an image to begin.")