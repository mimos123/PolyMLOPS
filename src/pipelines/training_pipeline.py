"""
ZenML Training Pipeline – CIFAR-10 CNN classifier.
"""
from zenml import pipeline

from src.steps.ingest_data    import ingest_data
from src.steps.validate_data  import validate_data
from src.steps.split_data     import split_data
from src.steps.preprocess     import preprocess
from src.steps.train          import train
from src.steps.evaluate       import evaluate
from src.steps.register_model import register_model
from src.steps.export_model   import export_model


@pipeline(name="training_pipeline", enable_cache=False)
def training_pipeline(
    epochs: int = 20,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    subset: int = 0,
    max_samples: int = 0,
):
    data = ingest_data(max_samples=max_samples)
    data = validate_data(data)
    train_data, test_data = split_data(data)
    train_p, test_p = preprocess(train_data, test_data)
    model = train(train_p, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, subset=subset)
    metrics = evaluate(model, test_p)
    register_model(model, metrics)
    export_model(model)
