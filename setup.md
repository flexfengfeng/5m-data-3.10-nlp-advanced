# 3.10 NLP Advanced: Google Colab Setup

This lesson uses **Google Colab** with GPU acceleration to train deep learning models (BERT, GPT). Colab is free, requires no local installation, and provides access to powerful NVIDIA GPUs.

---

## Prerequisites

- A Google account (Gmail)
- Internet connection
- No local software installation needed

---

## Step 1: Open Course Notebooks in Colab

### Option A: From GitHub (Recommended)

1. Go to [https://colab.research.google.com](https://colab.research.google.com)
2. Click **File** → **Open notebook**
3. Click the **GitHub** tab
4. Paste your course repository URL (e.g., `https://github.com/yourorg/ml-course`)
5. Select the notebook you want to open (e.g., `3.10_intro_deep_learning.ipynb`)
6. Click to open it in Colab

The notebook will open in Colab. Any changes you make will be temporary (not saved to GitHub) unless you explicitly save them to your Google Drive or GitHub.

### Option B: From Google Drive

1. Upload a notebook file (`.ipynb`) to your Google Drive
2. Right-click the file → **Open with** → **Google Colaboratory**
3. The notebook opens in Colab

### Option C: Create a New Notebook

1. Go to [https://colab.research.google.com](https://colab.research.google.com)
2. Click **File** → **New notebook**
3. A blank Jupyter notebook opens in Colab
4. Start writing code

---

## Step 2: Enable GPU Acceleration

This is critical for training BERT/GPT models. Without GPU, training will be very slow (potentially hours instead of minutes).

1. Click **Runtime** (top menu)
2. Select **Change runtime type**
3. A dialog opens:
   - **Runtime type:** Select **Python 3**
   - **Hardware accelerator:** Select **GPU** (or **TPU** for even more power)
4. Click **Save**

Colab restarts with GPU enabled. You'll see "GPU" displayed next to the runtime info at the top.

**Verify GPU is available:**

Run this cell to check:

```python
import torch
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU device:", torch.cuda.get_device_name(0))
    print("GPU memory:", torch.cuda.get_device_properties(0).total_memory / 1e9, "GB")
else:
    print("WARNING: GPU not available. Go to Runtime > Change runtime type and select GPU.")
```

Expected output (with GPU):
```
PyTorch version: 2.x.x
CUDA available: True
GPU device: NVIDIA Tesla K80 (or T4, P100, etc.)
GPU memory: XX GB
```

If CUDA is False, GPU is not enabled. Repeat Step 2.

---

## Step 3: Install Required Libraries

Run this cell once at the start of your notebook:

```bash
pip install torch transformers datasets evaluate scikit-learn pandas numpy matplotlib seaborn
```

This installs:
- **torch**: Deep learning framework (PyTorch)
- **transformers**: Hugging Face library for BERT, GPT, and other pre-trained models
- **datasets**: Hugging Face Datasets for easy data loading
- **evaluate**: Evaluation metrics (accuracy, F1, etc.)
- **scikit-learn**: Classical ML algorithms (for comparison)
- **pandas, numpy**: Data manipulation
- **matplotlib, seaborn**: Visualisation

---

## Step 4: Smoke Test — Verify Everything Works

Create and run this test cell:

```python
# ============================================================
# SMOKE TEST: Verify GPU, PyTorch, Transformers
# ============================================================

import torch
import transformers
from transformers import AutoTokenizer, AutoModel
import pandas as pd
import numpy as np

print("✓ Basic imports successful")

# Test GPU
print(f"✓ GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  Device: {torch.cuda.get_device_name(0)}")

# Test transformers
print(f"✓ Transformers version: {transformers.__version__}")

# Load a small pre-trained model (this downloads ~200MB)
print("\nDownloading BERT model (this takes 1-2 minutes on first run)...")
try:
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModel.from_pretrained("bert-base-uncased")
    print("✓ BERT model loaded successfully")
    print(f"  Model has {sum(p.numel() for p in model.parameters())} parameters")
except Exception as e:
    print(f"✗ Error loading BERT: {e}")

# Quick tokenisation test
test_text = "The quick brown fox jumps over the lazy dog."
tokens = tokenizer(test_text, return_tensors="pt")
print(f"\n✓ Tokenisation works")
print(f"  Input: '{test_text}'")
print(f"  Tokens: {tokenizer.convert_ids_to_tokens(tokens['input_ids'][0])}")

# Quick embedding test
with torch.no_grad():
    outputs = model(**tokens)
    embeddings = outputs.last_hidden_state
    print(f"✓ Model inference works")
    print(f"  Embedding shape: {embeddings.shape}")
    print(f"  (sequence_length=8+2, hidden_dim=768)")

print("\n" + "="*60)
print("✅ All smoke tests passed!")
print("="*60)
print("\nYou're ready to begin lesson 3.10.")
print("Note: Model downloads happen in the first notebook cell that loads them.")
print("Expect 1-2 minutes of waiting during first load.")
```

Expected output:
```
✓ Basic imports successful
✓ GPU available: True
  Device: NVIDIA Tesla K80
✓ Transformers version: 4.30.x
✓ BERT model loaded successfully
  Model has 109,482,240 parameters
✓ Tokenisation works
  Input: 'The quick brown fox jumps over the lazy dog.'
  Tokens: ['[CLS]', 'the', 'quick', 'brown', 'fox', 'jumps', 'over', 'the', 'lazy', 'dog', '.', '[SEP]']
✓ Model inference works
  Embedding shape: torch.Size([1, 12, 768])

============================================================
✅ All smoke tests passed!
============================================================
```

---

## Step 5: Understanding Model Download Times

BERT and GPT models are large (100MB–500MB). The first time you load a model in a notebook, Colab downloads it (1–2 minutes depending on model size and connection).

**To avoid surprises:**

1. **Run the model-loading cell first**: In the first notebook, load your model early so download happens upfront
2. **Use `cache_dir` wisely**: By default, Colab caches models in `/root/.cache`. They persist within your Colab session but are cleared when the session ends
3. **Check file sizes**:
   - BERT-base: ~400MB
   - GPT-2: ~500MB
   - GPT-3.5: Not available in Colab (too large); use API instead
   - DistilBERT: ~250MB (faster, smaller alternative)

Example:
```python
# Load model with explicit cache directory
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "bert-base-uncased",
    cache_dir="/root/.cache/huggingface"  # Explicit cache location
)
# First run: ~1-2 min to download
# Subsequent runs in same session: instant (cached)
```

---

## Step 6: Optional — Ollama for Local LLMs (Advanced)

**Ollama** lets you run small language models locally on your laptop (not in Colab). This is optional, required only for the end-of-lesson extension.

### System Requirements for Ollama

- **RAM**: 8GB minimum (16GB recommended)
- **Disk**: 10GB+ free space
- **Supported**: macOS, Linux, Windows (via WSL)
- **Not available**: Chromebooks, cloud-only systems

### Installation

1. Download Ollama from [https://ollama.com/download](https://ollama.com/download)
2. Install and run it (it starts a local server on `http://localhost:11434`)
3. Pull a small model (in terminal):
   ```bash
   ollama pull phi3   # 2.5GB, fast
   # or
   ollama pull llama2 # 3.8GB, balanced
   # or
   ollama pull mistral # 4.1GB, powerful
   ```

4. In Python (on your laptop, NOT in Colab):
   ```python
   import ollama
   
   response = ollama.generate(
       model="phi3",
       prompt="What is machine learning?",
       stream=False
   )
   print(response['response'])
   ```

**If you have Ollama set up**, you can do the optional "Talk to a Local LLM" section in the 3.10 advanced notebook. If not, that section is skipped — all required content works in Colab.

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'transformers'"

**Solution:** Run the pip install cell again:
```python
!pip install transformers
```

The `!` prefix runs shell commands in Colab.

### Issue: "CUDA out of memory" error during training

**Causes:**
- Batch size too large for GPU memory
- Model too large
- GPU memory fragmented

**Solutions:**
1. Reduce batch size:
   ```python
   batch_size = 8  # Try 4 or 2 if still OOM
   ```
2. Restart runtime to clear memory: **Runtime** → **Restart runtime**
3. Use a smaller model (e.g., DistilBERT instead of BERT)

### Issue: Model downloads are extremely slow

**Causes:**
- Network issue
- Large model
- Hugging Face servers temporarily slow

**Solutions:**
1. Check internet connection
2. Use a smaller model (DistilBERT, tiny models)
3. Try again later

### Issue: GPU not showing in Runtime settings

**Solution:**
- Colab occasionally runs out of GPUs (high demand)
- Close the notebook, wait a few minutes, try again
- Check if you have free GPU quota (Colab free tier has limits)

### Issue: "RuntimeError: expected scalar type Double but found Float"

**Cause:** Tensor dtype mismatch (float32 vs float64)

**Solution:**
```python
# Convert input to float32
inputs = inputs.to(torch.float32)

# Or set model to float32
model = model.to(torch.float32)
```

### Issue: Notebook keeps timing out or disconnecting

**Solutions:**
1. Colab disconnects inactive notebooks after 30 mins (free tier)
   - Keep the tab active or set up periodic ping
2. Long training runs: Save checkpoints frequently
   ```python
   # Save every epoch
   model.save_pretrained(f"checkpoint_epoch_{epoch}")
   ```

---

## Best Practices for Colab Notebooks

1. **Save to Google Drive often:**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   
   # Save model
   model.save_pretrained('/content/drive/My Drive/models/fine_tuned_bert')
   ```

2. **Structure long notebooks with sections:**
   - Setup & imports
   - Data loading & exploration
   - Model training
   - Evaluation & results
   - Conclusions

3. **Clear outputs between runs:**
   ```
   Edit → Clear all outputs
   ```

4. **Use code folding for readability:**
   - Click the arrow next to cell numbers to collapse cells

5. **Monitor GPU/RAM usage:**
   ```python
   !nvidia-smi  # Show GPU status
   !free -h     # Show RAM usage
   ```

---

## Next Steps

Once setup is complete:

1. Open the first 3.10 notebook in Colab
2. Run the smoke test
3. Proceed through the lesson at your own pace
4. Use GPU-powered models with confidence!

---

## Resources

- [Colab documentation](https://colab.research.google.com/notebooks/intro.ipynb)
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers)
- [PyTorch tutorials](https://pytorch.org/tutorials)
- [Ollama documentation](https://ollama.com/docs)
