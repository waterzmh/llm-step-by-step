from pathlib import Path

import torch

from model import MiniLM


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "runs" / "learning-08-inference" / "model.pt"


def load_model_package(path=DEFAULT_MODEL_PATH):
    package = torch.load(path, map_location="cpu", weights_only=True)
    config = package["model_config"]
    if config["vocabulary_size"] != len(package["vocabulary"]):
        raise ValueError("模型配置的词表大小与模型包里的词表不一致")
    model = MiniLM(**config)
    model.load_state_dict(package["model_state_dict"])
    return model, package


def save_model_package(path, model, package):
    torch.save(
        {
            "model_config": package["model_config"],
            "vocabulary": package["vocabulary"],
            "model_state_dict": model.state_dict(),
        },
        path,
    )
