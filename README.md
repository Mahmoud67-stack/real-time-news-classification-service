# Real-Time News Classification Service

Compare a lexical topic classifier with a small pretrained BERT fine-tuned on
the same AG News training sample. Evaluate both on an independently sampled
portion of the official test split. The training run also compares a half-precision
checkpoint after restoring it to FP32 inference.

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements.txt
python -m unittest -v
python train.py --output news-run
$env:NEWS_MODEL = "news-run/lexical.joblib"
python -m uvicorn app:app --host 127.0.0.1 --port 8080
```

POST an article as `{"text":"..."}` to `/classify`. The FastAPI demo serves the
lexical model. It abstains on low confidence or unusual vocabulary and exposes in-memory
request, review, and mean latency metrics via `/metrics`. No article text is stored.
These thresholds are illustrative and softmax or lexical probabilities may be
miscalibrated. Joblib can execute code on load, so use your own locally trained artifact.

The code retrieves pinned [AG News](https://huggingface.co/datasets/fancyzhx/ag_news)
and [BERT](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) inputs at runtime.
Model files, retrieved article text and datasets are not bundled or redistributed.
The benchmark measures checkpoint size, not compressed serving memory or speed.

A verified run with seed 42 used 800 training and 400 test articles. The lexical model
reached 77.25% accuracy and the fine-tuned BERT reached 79.00%. Checkpoint compression
reduced the file from 17,562,669 to 8,786,438 bytes with the same measured accuracy.
These results apply to the pinned samples and are not full-split benchmark claims.
