"""File I/O utilities for CGEM."""

from __future__ import annotations

import io
import json
import os
import pickle

import pandas as pd
import requests


def get_files(folder_path: str) -> list[str]:
    if folder_path[-1] != "/":
        folder_path += "/"
    return [f for f in os.listdir(folder_path) if not f.startswith(".")]


def get_path(string: str) -> str:
    if "/" not in string:
        return "" if "." in string else string
    parts = string.split("/")
    if "." not in parts[-1]:
        return string if string.endswith("/") else string + "/"
    return "/".join(parts[:-1]) + "/"


def ensure_path(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path)


def read_json(filename: str) -> dict:
    with open(filename, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(filename: str, obj, pretty: bool = True) -> None:
    path = get_path(filename)
    if path:
        ensure_path(path)
    with open(filename, "w", encoding="utf-8") as fh:
        if pretty:
            json.dump(obj, fh, sort_keys=True, indent=2, separators=(",", ": "))
        else:
            json.dump(obj, fh, sort_keys=True)


def export_model(filename: str, model_object) -> None:
    with open(filename, "wb") as fh:
        pickle.dump(model_object, fh)


def import_model(filename: str):
    with open(filename, "rb") as fh:
        return pickle.load(fh)


def read_github_csv(csv_url: str) -> pd.DataFrame:
    response = requests.get(csv_url, timeout=60)
    response.raise_for_status()
    return pd.read_csv(io.StringIO(response.content.decode("utf-8")))


def try_get_default(dictionary: dict, key, default=0.0):
    return dictionary.get(key, default)
