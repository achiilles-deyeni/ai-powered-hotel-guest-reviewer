from pathlib import Path
import re
from typing import Any

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import joblib
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords
import uvicorn

app = FastAPI(
    title='Hotel Guest Reviewer',
    description='A simple API to review hotel guests',
    version='1.0.0'
)

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / 'templates'))
MODEL_CANDIDATES = [
    BASE_DIR / 'models' / 'hotel_review_logistic_model.pkl',
    BASE_DIR / 'models' / 'hotel_review_svm_model.pkl',
    BASE_DIR / 'models' / 'hotel_review_model.pkl',
]


def _resolve_model_path() -> Path | None:
    for candidate in MODEL_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def _load_sentiment_model() -> Any:
    model_path = _resolve_model_path()
    if model_path is not None:
        return joblib.load(model_path)
    return None


SENTIMENT_MODEL = _load_sentiment_model()
ps = PorterStemmer()


def _build_stopwords() -> set[str]:
    try:
        return set(stopwords.words('english'))
    except LookupError:
        # Fallback set in case nltk stopwords are not downloaded.
        return {
            'a', 'an', 'the', 'and', 'or', 'is', 'are', 'was', 'were', 'to',
            'of', 'in', 'on', 'for', 'with', 'this', 'that', 'it', 'at', 'as'
        }


all_stopwords = _build_stopwords()


def _extract_vectorizer_classifier(model: Any) -> tuple[Any, Any]:
    if isinstance(model, dict):
        count_vec = model.get('count_vec') or model.get('vectorizer') or model.get('cv')
        classifier = model.get('classifier') or model.get('model') or model.get('clf')
        return count_vec, classifier

    if isinstance(model, (list, tuple)) and len(model) >= 2:
        return model[0], model[1]

    # Support objects saved with attributes instead of dict keys.
    count_vec = (
        getattr(model, 'count_vec', None)
        or getattr(model, 'vectorizer', None)
        or getattr(model, 'cv', None)
    )
    classifier = (
        getattr(model, 'classifier', None)
        or getattr(model, 'model', None)
        or getattr(model, 'clf', None)
    )
    return count_vec, classifier


def _heuristic_sentiment(review: str) -> tuple[str, float]:
    positive_words = {
        'excellent',
        'great',
        'good',
        'clean',
        'friendly',
        'amazing',
        'comfortable',
        'love',
        'perfect',
        'nice'
    }
    negative_words = {
        'bad',
        'dirty',
        'poor',
        'terrible',
        'awful',
        'hate',
        'noisy',
        'worst',
        'rude',
        'uncomfortable'
    }

    tokens = [token.strip('.,!?;:()[]{}\'\"').lower() for token in review.split()]
    pos_hits = sum(1 for token in tokens if token in positive_words)
    neg_hits = sum(1 for token in tokens if token in negative_words)

    if pos_hits >= neg_hits:
        score = 0.55 + min(pos_hits, 5) * 0.08
        return 'liked', round(min(score, 0.95), 2)

    score = 0.55 + min(neg_hits, 5) * 0.08
    return 'not liked', round(min(score, 0.95), 2)


def predict_sentiment(review: str) -> tuple[str, float, str]:
    if SENTIMENT_MODEL is None:
        label, confidence = _heuristic_sentiment(review)
        return label, confidence, 'heuristic-fallback'

    gt = review
    review = re.sub('[^a-zA-Z]', ' ', gt)
    review = review.lower().split()
    review = [ps.stem(word) for word in review if word not in set(all_stopwords)]
    review = ' '.join(review)

    count_vec, classifier = _extract_vectorizer_classifier(SENTIMENT_MODEL)

    if count_vec is not None and classifier is not None:
        gt_vec = count_vec.transform([review]).toarray()
        prediction = classifier.predict(gt_vec)
        sentiment = 'liked' if prediction[0] == 1 else 'not liked'

        confidence = 0.5
        if hasattr(classifier, 'predict_proba'):
            probabilities = classifier.predict_proba(gt_vec)[0]
            confidence = float(max(probabilities))

        return sentiment, round(confidence, 2), 'ml-model'

    try:
        prediction = SENTIMENT_MODEL.predict([review])[0]
    except ValueError:
        # Model likely expects a numeric feature matrix, not raw text.
        label, confidence = _heuristic_sentiment(gt)
        return label, confidence, 'incompatible-model-fallback'

    label = str(prediction).lower().strip()
    if label in {'positive', 'pos', '1', 'liked'}:
        sentiment = 'liked'
    elif label in {'negative', 'neg', '0', 'not liked'}:
        sentiment = 'not liked'
    else:
        sentiment = 'liked' if str(prediction) in {'1', 'True', 'true'} else 'not liked'

    confidence = 0.5
    if hasattr(SENTIMENT_MODEL, 'predict_proba'):
        probabilities = SENTIMENT_MODEL.predict_proba([review])[0]
        confidence = float(max(probabilities))

    return sentiment, round(confidence, 2), 'ml-model'

@app.get('/', response_class=HTMLResponse)
def main(request: Request):
    return templates.TemplateResponse('index.html', {'request': request})

@app.post('/submit_review')
def submit_review(review: str = Form(...)):
    sentiment, confidence, source = predict_sentiment(review)
    return {
        'message': 'Review analyzed successfully',
        'review': review,
        'sentiment': sentiment,
        'confidence': confidence,
        'model_source': source
    }


if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000)