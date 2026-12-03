"""Источники данных для интерфейса: встроенные наборы, свой CSV, папка со снимками."""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits, load_wine
from sklearn.preprocessing import LabelEncoder

MIN_PER_CLASS = 20
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray                      # метки 0..K-1
    class_names: list
    label: str                         # короткое название для заголовка
    kind: str                          # "table" | "image"
    images: np.ndarray | None = None   # (n, h, w) для показа объекта
    image_cmap: str = "gray"
    feature_names: list | None = None
    notes: list = field(default_factory=list)


# ---------------- встроенные наборы ----------------
BRAIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "brain_tumor")
BRAIN_NAME = "Рак мозга – опухоли на МРТ"

BUILTIN = {
    "Digits – рукописные цифры (10 классов)": "digits",
    BRAIN_NAME: "brain",
    "Wine – сорта вина (3 класса)": "wine",
}

_TARGET_NAMES = ("class", "label", "target", "diagnosis", "tumor", "tumour", "type", "y")
_SERVICE_NAMES = ("id", "image", "name", "file", "filename", "path", "patient", "patient_id", "index", "unnamed: 0")


class DataMissing(Exception):
    """Встроенный набор ещё не положен в папку проекта."""


def _load_brain() -> Dataset:
    if not os.path.isdir(BRAIN_DIR):
        raise DataMissing()
    csvs = sorted(f for f in os.listdir(BRAIN_DIR) if f.lower().endswith(".csv"))
    if csvs:
        data = open(os.path.join(BRAIN_DIR, csvs[0]), "rb").read()
        cols = csv_columns(data)
        target = next((c for c in cols if c.strip().lower() in _TARGET_NAMES), cols[-1])
        drop = tuple(c for c in cols if c.strip().lower() in _SERVICE_NAMES and c != target)
        ds = load_csv(data, target, drop, "Рак мозга")
        ds.notes.insert(0, f"Файл: data/brain_tumor/{csvs[0]}, класс – столбец «{target}».")
        return ds
    has_images = any(os.path.splitext(f)[1].lower() in IMG_EXT for _, _, fs in os.walk(BRAIN_DIR) for f in fs)
    if has_images:
        ds = load_images(BRAIN_DIR, 64, 250)
        ds.label = "Рак мозга (МРТ)"
        return ds
    raise DataMissing()


def load_builtin(name: str) -> Dataset:
    key = BUILTIN[name]
    if key == "brain":
        return _load_brain()
    if key == "digits":
        b = load_digits()
        return Dataset(b.data, b.target, [str(n) for n in b.target_names], "Digits", "table",
                       images=b.data.reshape(-1, 8, 8), image_cmap="Greys")
    b = load_wine()
    return Dataset(b.data, b.target, [str(n) for n in b.target_names], "Wine", "table",
                   feature_names=list(b.feature_names))


# ---------------- свой CSV ----------------
def _read_csv(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding_errors="replace")


def csv_columns(data: bytes) -> list:
    df = pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding_errors="replace", nrows=5)
    return [str(c) for c in df.columns]


def load_csv(data: bytes, target: str, drop: tuple = (), label: str = "CSV") -> Dataset:
    df = _read_csv(data)
    df.columns = [str(c) for c in df.columns]
    if target not in df.columns:
        raise ValueError(f"В файле нет столбца «{target}».")
    notes = []
    df = df.dropna(subset=[target])
    y_raw = df[target]
    if pd.api.types.is_float_dtype(y_raw) and y_raw.nunique() > 20:
        raise ValueError(f"Столбец «{target}» похож на непрерывную величину (задача регрессии). "
                         "Выберите столбец с классом: например, 0/1 или название диагноза.")
    feats = df.drop(columns=[target, *[c for c in drop if c in df.columns]])
    non_num = [c for c in feats.columns if not pd.api.types.is_numeric_dtype(feats[c])]
    if non_num:
        notes.append("Нечисловые столбцы пропущены: " + ", ".join(non_num[:8]) + ("…" if len(non_num) > 8 else ""))
        feats = feats.drop(columns=non_num)
    feats = feats.dropna(axis=1, how="all")
    if feats.shape[1] < 2:
        raise ValueError("После отбора осталось меньше двух числовых признаков.")
    feats = feats.fillna(feats.median(numeric_only=True))
    y_str = y_raw.astype(str)
    counts = y_str.value_counts()
    keep = counts[counts >= MIN_PER_CLASS].index
    if len(keep) < 2:
        raise ValueError(f"Нужно минимум 2 класса, в каждом не меньше {MIN_PER_CLASS} объектов. "
                         f"Сейчас: {dict(counts.head(6))}")
    if len(keep) < len(counts):
        notes.append(f"Отброшены редкие классы (меньше {MIN_PER_CLASS} объектов): "
                     + ", ".join(map(str, counts.index.difference(keep))))
    mask = y_str.isin(keep).to_numpy()
    enc = LabelEncoder().fit(y_str[mask])
    return Dataset(feats.to_numpy(dtype=float)[mask], enc.transform(y_str[mask]), [str(c) for c in enc.classes_],
                   label, "table", feature_names=list(feats.columns), notes=notes)


# ---------------- папка со снимками ----------------
def _hog_features(arr: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image
    from skimage.feature import hog
    cell = max(size // 4, 8)
    h = hog(arr, orientations=9, pixels_per_cell=(cell, cell), cells_per_block=(2, 2), feature_vector=True)
    small = np.asarray(Image.fromarray(arr).resize((8, 8)), dtype=float).ravel() / 255.0
    return np.concatenate([h, small])


def load_images(folder: str, size: int = 64, per_class: int = 250, seed: int = 0) -> Dataset:
    from PIL import Image
    folder = folder.strip().strip('"').strip("'")
    if not folder or not os.path.isdir(folder):
        raise ValueError("Папка не найдена. Укажите путь к папке, внутри которой лежат подпапки с классами.")
    by_class: dict = {}
    for root, _, files in os.walk(folder):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                cls = os.path.basename(root)
                if os.path.abspath(root) == os.path.abspath(folder):
                    continue                       # файлы прямо в корне класса не определяют
                by_class.setdefault(cls, []).append(os.path.join(root, f))
    by_class = {c: p for c, p in by_class.items() if len(p) >= MIN_PER_CLASS}
    if len(by_class) < 2:
        raise ValueError("Нужны минимум две подпапки-класса, в каждой не меньше "
                         f"{MIN_PER_CLASS} изображений (jpg/png/bmp). Структура вида: "
                         "папка/glioma/*.jpg, папка/notumor/*.jpg …")
    rng = np.random.default_rng(seed)
    names = sorted(by_class)
    X, y, imgs, notes = [], [], [], []
    for k, c in enumerate(names):
        paths = by_class[c]
        if len(paths) > per_class:
            paths = [paths[i] for i in rng.choice(len(paths), per_class, replace=False)]
        for p in paths:
            try:
                im = Image.open(p).convert("L").resize((size, size))
            except Exception:
                continue
            a = np.asarray(im, dtype=np.uint8)
            imgs.append(a)
            X.append(_hog_features(a, size))
            y.append(k)
    notes.append(f"Загружено {len(y)} снимков, классов: {len(names)}. Признаки: гистограммы градиентов (HOG) + сжатый снимок 8×8.")
    return Dataset(np.asarray(X, dtype=float), np.asarray(y), names, "МРТ-снимки", "image",
                   images=np.asarray(imgs), image_cmap="gray", notes=notes)
