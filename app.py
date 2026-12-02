"""Serve topic scores with aggregate latency and abstention counters."""

import os
from collections import Counter
from contextlib import asynccontextmanager
from threading import Lock
from time import perf_counter

import joblib
from decision import decide
from fastapi import FastAPI
from pydantic import BaseModel, Field


class Monitor:
    def __init__(self):
        self.lock = Lock()
        self.events = Counter()
        self.total_ms = 0.0

    def observe(self, result, elapsed_ms):
        with self.lock:
            self.events["requests"] += 1
            if result["category"] is None:
                self.events["review"] += 1
            else:
                self.events["accepted"] += 1
            self.events.update(result["review_reasons"])
            self.total_ms += elapsed_ms

    def snapshot(self):
        with self.lock:
            count = self.events["requests"]
            return {
                "counts": dict(self.events),
                "mean_latency_ms": self.total_ms / count if count else None,
            }


@asynccontextmanager
async def lifespan(service):
    service.state.model = joblib.load(os.environ["NEWS_MODEL"])
    if list(service.state.model.classes_) != [0, 1, 2, 3]:
        raise ValueError("model labels must follow AG News class order")
    service.state.monitor = Monitor()
    yield


app = FastAPI(title="Real-Time News Classification", lifespan=lifespan)


class Article(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


@app.post("/classify")
def classify(article: Article):
    started = perf_counter()
    model = app.state.model
    vectorizer = model.steps[0][1]
    terms = vectorizer.build_analyzer()(article.text)
    coverage = sum(term in vectorizer.vocabulary_ for term in terms) / len(terms) if terms else 0
    probabilities = model.predict_proba([article.text])[0]
    result = decide(probabilities.tolist(), coverage)
    app.state.monitor.observe(result, (perf_counter() - started) * 1000)
    return result


@app.get("/metrics")
def metrics():
    return app.state.monitor.snapshot()
