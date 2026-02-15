# Quick Start Guide — Chest X-Ray Generator & Paper Figures

Follow these steps on **Windows, macOS, or Linux** to run the app and generate all paper figures.

---

## 1. Prerequisites

- **Python 3.8 or newer**  
  Check: open a terminal and run:
  ```bash
  python --version
  ```
  On some systems the command is `python3`:
  ```bash
  python3 --version
  ```
- **pip** (usually comes with Python)

---

## 2. Get the project

- Either **clone** the repo or **download and unzip** the project.
- Open a terminal and go into the project folder, for example:
  ```bash
  cd path/to/chest
  ```
  Replace `path/to/chest` with your actual path (e.g. `C:\Users\You\chest` on Windows, `~/chest` on Mac/Linux).

---

## 3. Virtual environment (recommended)

Using a virtual environment keeps dependencies isolated.

**Windows (Command Prompt or PowerShell):**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**Windows (Git Bash):**
```bash
python -m venv .venv
source .venv/Scripts/activate
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

You should see `(.venv)` in the prompt. From here, use `python` (or `python3` if that’s what you used to create the venv).

---

## 4. Install dependencies

From the **project root** (same folder as `requirements.txt`), run:

**If you use `python`:**
```bash
pip install -r requirements.txt
```

**If you use `python3`:**
```bash
pip3 install -r requirements.txt
```

Installation may take a few minutes (PyTorch is large). On **Linux/macOS**, if you get permission errors, use:
```bash
pip install --user -r requirements.txt
```

---

## 5. Checkpoint (for the Streamlit app)

The app needs the **trained model** in a folder named exactly:

- **`export_checkpoint (1)`**

It must sit **next to** `app.py` (inside the project root). If you have a zip of the checkpoint:

1. Unzip it.
2. Rename the folder to `export_checkpoint (1)` if it has another name.
3. Move it into the project root so you have:
   ```
   chest/
     app.py
     export_checkpoint (1)/
       config.json
       vae.pt
       unet_classical.pt
       unet_quantum.pt
       text_encoder.pt
       tokenizer.pt
       scheduler/
       ...
   ```

If this folder is missing, the **paper figure script** still runs (it only needs the checkpoint for the optional sample X-ray images, which are currently disabled). The **Streamlit app** will show an error until the checkpoint is in place.

---

## 6. Generate paper figures (diagrams + charts)

This creates all PDFs used in the paper and puts them in `images/`.

From the **project root**, run:

```bash
python generate_paper_images.py
```

Or, if your command is `python3`:

```bash
python3 generate_paper_images.py
```

**What you get:**

- `images/system_overview.pdf` — pipeline diagram  
- `images/architecture.pdf` — U-Net denoiser diagram  
- `images/vae_blocks.pdf` — VAE encoder/decoder diagram  
- `images/comparison_table.pdf` — PSNR bar chart (quantum vs classical)  
- `images/training_curves.pdf` — loss curves  

The script creates the `images/` folder if it doesn’t exist. No GPU required; it runs on CPU.

---

## 7. Run the Streamlit app (generate chest X-rays from text)

From the **project root**, run:

```bash
streamlit run app.py
```

Or:

```bash
python -m streamlit run app.py
```

Your browser should open to a local URL (e.g. `http://localhost:8501`). If it doesn’t, open that URL manually.

In the app you can:

- Type or pick a radiology-style prompt (e.g. “no acute cardiopulmonary process”, “right lower lobe pneumonia”).
- Choose **Classical** or **Quantum** model.
- Set diffusion steps and seed, then click **Generate image** to create a chest X-ray.

To stop the app: in the terminal press **Ctrl+C**.

---

## 8. Summary — one-shot commands (after install)

**Generate all paper figures:**
```bash
python generate_paper_images.py
```

**Run the web app:**
```bash
streamlit run app.py
```

---

## 9. Troubleshooting

| Issue | What to do |
|-------|------------|
| `python` not found | Try `python3` everywhere. On Windows, install Python from python.org and tick “Add to PATH”. |
| `pip` not found | Run `python -m ensurepip` or `python3 -m ensurepip`, then `python -m pip install -r requirements.txt`. |
| Permission error on install | Use `pip install --user -r requirements.txt` or run the terminal as administrator (Windows). |
| Streamlit says checkpoint not found | Ensure the folder is named exactly `export_checkpoint (1)` and is in the same directory as `app.py`. |
| Figures not found in LaTeX | Compile the paper from the **project root** so that the path `images/...` is correct, or put `paper.tex` in the root and keep the `images/` folder next to it. |
| Slow or out-of-memory | The figure script is light. The Streamlit app uses more memory/GPU when loading the model; close other apps or use the “Classical” model only. |

---

## 10. Project layout (what you need)

```
chest/
  app.py                    # Streamlit app
  model_loader.py           # Loads checkpoint, runs generation
  generate_paper_images.py  # Creates paper figure PDFs
  requirements.txt
  export_checkpoint (1)/    # Required for the app (see step 5)
  images/                   # Output folder for figure PDFs
  paper.tex                 # IEEE paper (figures reference images/*.pdf)
  QUICKSTART.md             # This file
```

After following steps 1–6, you can generate all paper figures on any OS; after step 5, you can also run the app and create chest X-ray images seamlessly.
