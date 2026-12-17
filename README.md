# Flower Classifier

A MobileNetV2 transfer-learning classifier for the TensorFlow flower photos dataset (5 classes), with a FastAPI app that predicts the type of flower in an uploaded photo.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -e ".[dev]"
```

## Pipeline

```bash
python -m flower_classifier.flower_data          # download, split, augment -> data/
python -m flower_classifier.flower_model         # train one run, logged to MLflow
python -m flower_classifier.flower_model --multirun train.learning_rate=0.001,0.0001 model.dense_units=256,512
mlflow ui                                        # compare runs at http://localhost:5000
```

Copy the chosen run's `flower_model.keras`, `class_names.json` and `config.yaml` from its `outputs/` or `multirun/` folder into `models/`.

## Web app

```bash
uvicorn flower_classifier.flower_web:app --reload    # http://localhost:8000
pytest                                               # tests, with coverage
```

## Docker

```bash
docker build -t flower-classifier .
docker run -p 8000:8000 flower-classifier
```

## Layout

- `conf/config.yaml`: all data, model, training and tracking settings (Hydra)
- `src/flower_classifier/flower_data.py`: download, split, augment and load the dataset
- `src/flower_classifier/flower_model.py`: build, train, tune, evaluate and save the model
- `src/flower_classifier/flower_web.py`: FastAPI upload app
- `tests/`: pytest suite
