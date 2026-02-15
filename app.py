"""
Streamlit app: generate chest X-ray images from text using the trained diffusion model.
Run: streamlit run app.py
"""

import streamlit as st
from pathlib import Path

from model_loader import load_pipeline, generate

# Checkpoint lives in this folder next to app.py (export from notebook)
CHECKPOINT_DIR = Path(__file__).resolve().parent / "export_checkpoint"


@st.cache_resource
def get_pipeline():
    """Load models once and cache."""
    return load_pipeline(CHECKPOINT_DIR)


def main():
    st.set_page_config(
        page_title="Chest X-Ray Generator",
        page_icon="🫁",
        layout="centered",
    )

    st.title("🫁 Chest X-Ray from Text")
    st.markdown(
        "Describe a chest X-ray finding (e.g. disease or normal) and generate a synthetic image using the trained diffusion model."
    )

    if not CHECKPOINT_DIR.is_dir():
        st.error(
            f"Checkpoint folder not found: `{CHECKPOINT_DIR}`. "
            "Place your exported checkpoint in that folder and run the app again."
        )
        st.stop()

    with st.spinner("Loading model..."):
        try:
            pipeline = get_pipeline()
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            st.stop()

    st.success("Model loaded.")

    # Ready-made templates (fill the text area when clicked)
    TEMPLATES = [
        ("Normal", "no acute cardiopulmonary process"),
        ("Pneumonia", "right lower lobe pneumonia"),
        ("Bilateral effusion", "bilateral pleural effusion"),
        ("Cardiomegaly", "enlarged cardiac silhouette"),
        ("Left lung opacity", "left lung opacity"),
        ("Pulmonary edema", "pulmonary edema"),
        ("Atelectasis", "atelectasis"),
    ]

    # Apply template fill before the text_area is created (Streamlit doesn't allow
    # modifying a key after its widget is instantiated)
    if "template_fill" in st.session_state:
        st.session_state["prompt_input"] = st.session_state.pop("template_fill")
    if "prompt_input" not in st.session_state:
        st.session_state["prompt_input"] = "no acute cardiopulmonary process"

    st.subheader("Describe the chest X-ray")
    prompt = st.text_area(
        "Enter or edit the description below",
        value=st.session_state["prompt_input"],
        placeholder="e.g. right lower lobe pneumonia, bilateral pleural effusion",
        height=100,
        key="prompt_input",
        label_visibility="collapsed",
    )

    st.caption("Ready-made templates:")
    cols = st.columns(len(TEMPLATES))
    for col, (label, template_text) in zip(cols, TEMPLATES):
        with col:
            if st.button(label, key=f"tpl_{label}"):
                st.session_state["template_fill"] = template_text
                st.rerun()

    # Model and generation settings
    st.subheader("Settings")
    col1, col2, col3 = st.columns(3)
    with col1:
        model_type = st.radio(
            "Model",
            options=["classical", "quantum"],
            format_func=lambda x: "Classical UNet" if x == "classical" else "Quantum UNet",
            help="Classical is faster; quantum uses PennyLane (slower on CPU).",
        )
    with col2:
        num_steps = st.slider(
            "Diffusion steps",
            min_value=20,
            max_value=100,
            value=50,
            step=5,
            help="More steps → higher quality but slower. Fewer steps → faster but noisier.",
        )
        st.caption("More steps = better quality, slower. Fewer = faster, noisier.")
    with col3:
        seed = st.number_input(
            "Random seed",
            min_value=0,
            value=42,
            step=1,
            help="Same seed + same prompt = same image. Change seed for a different variation.",
        )
        st.caption("Same seed + prompt = same image. Change for new variation.")

    # Explain seed and steps
    with st.expander("What do Random seed and Diffusion steps do?"):
        st.markdown(
            """
            **Random seed**  
            The model starts from random noise. The seed controls that randomness.  
            - **Same seed + same prompt** → you get the **same image** every time (reproducible).  
            - **Different seed** → you get a **different variation** for the same description (e.g. another plausible chest X-ray with the same finding).

            **Diffusion steps**  
            The model gradually removes noise in a number of steps.  
            - **More steps** (e.g. 80–100) → **higher quality** and cleaner images, but **slower** generation.  
            - **Fewer steps** (e.g. 20–30) → **faster** generation, but the image can look **noisier** or less sharp.  
            A middle value (e.g. 50) is often a good trade-off.
            """
        )

    if st.button("Generate image", type="primary"):
        if not prompt.strip():
            st.warning("Please enter a description.")
        else:
            with st.spinner("Generating..."):
                try:
                    img = generate(
                        pipeline,
                        prompt=prompt.strip(),
                        model_type=model_type,
                        num_steps=num_steps,
                        seed=seed,
                    )
                    st.image(img, caption=prompt.strip(), use_container_width=True)
                except Exception as e:
                    st.error(f"Generation failed: {e}")

    # Example prompts
    with st.expander("Example prompts"):
        st.markdown(
            """
            - **Normal:** `no acute cardiopulmonary process`
            - **Pneumonia:** `right lower lobe pneumonia` or `left lung infiltrate`
            - **Effusion:** `bilateral pleural effusion` or `right pleural effusion`
            - **Cardiomegaly:** `enlarged cardiac silhouette` or `cardiomegaly`
            - **Other:** `left lung opacity`, `atelectasis`, `pulmonary edema`
            """
        )


if __name__ == "__main__":
    main()
