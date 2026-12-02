import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
from app import app
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


class ServingTests(unittest.TestCase):
    def test_unknown_vocabulary_gets_routed_and_counted_without_text(self):
        texts = ["global diplomacy", "sports match", "market profits", "software release"]
        model = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(texts, [0, 1, 2, 3])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.joblib"
            joblib.dump(model, path)
            with patch.dict("os.environ", {"NEWS_MODEL": str(path)}), TestClient(app) as client:
                response = client.post("/classify", json={"text": "unseenfloraplant"})
                self.assertEqual(response.status_code, 200)
                self.assertIsNone(response.json()["category"])
                metrics = client.get("/metrics").json()
                self.assertEqual(metrics["counts"]["unusual_vocabulary"], 1)
                self.assertNotIn("unseenfloraplant", repr(metrics))
