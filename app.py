import os
import json

from flask import Flask, render_template, request
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import joblib

app = Flask(__name__)
app.config["SECRET_KEY"] = "change_this_secret_key"

# Каталог та файл для моделі
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "kmeans_model.joblib")


def ensure_models_dir():
    """Створює директорію для моделей, якщо вона відсутня."""
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)


def generate_demo_data(n_samples: int = 200, random_state: int = 42) -> pd.DataFrame:
    """
    Генерує демонстраційний набір даних клієнтів інтернет-магазину.
    Поля умовні, але близькі до RFM-моделі.
    """
    rng = np.random.default_rng(random_state)

    # RecencyDays – скільки днів минуло з останньої покупки
    recency = rng.integers(1, 365, size=n_samples)
    # Frequency – кількість замовлень за період
    frequency = rng.integers(1, 30, size=n_samples)
    # Monetary – сума витрат за період
    monetary = rng.normal(loc=2000, scale=800, size=n_samples).clip(min=100)
    # TenureDays – скільки днів клієнт «з нами»
    tenure = rng.integers(30, 5 * 365, size=n_samples)

    df = pd.DataFrame(
        {
            "CustomerID": np.arange(1, n_samples + 1),
            "RecencyDays": recency,
            "Frequency": frequency,
            "Monetary": monetary.round(2),
            "TenureDays": tenure,
        }
    )
    return df


def prepare_data(df: pd.DataFrame):
    """
    Вибір числових ознак, масштабування та розрахунок PCA (2 компоненти).

    Повертає:
      - X_scaled (масштабовані ознаки)
      - pca_2d (координати у 2D-просторі)
      - feature_cols (список використаних ознак)
      - scaler (навчений StandardScaler)
      - pca (навчена PCA)
    """
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    # CustomerID / ID з кластеризації виключаємо
    feature_cols = [c for c in numeric_cols if c.lower() not in ["customerid", "id"]]
    if len(feature_cols) < 2:
        raise ValueError(
            "Недостатньо числових ознак для кластеризації (потрібно ≥ 2). "
            "Переконайтесь, що у файлі є числові стовпці."
        )

    X = df[feature_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=42)
    pca_2d = pca.fit_transform(X_scaled)

    return X_scaled, pca_2d, feature_cols, scaler, pca


def run_kmeans(X_scaled, n_clusters: int = 4, random_state: int = 42):
    """Запускає алгоритм K-means і повертає мітки кластерів та об’єкт моделі."""
    if n_clusters < 2:
        raise ValueError("Кількість кластерів має бути не менше 2.")

    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    labels = model.fit_predict(X_scaled)
    return labels, model


def build_summary(df_with_clusters: pd.DataFrame, feature_cols):
    """
    Формує плоску таблицю з min/mean/max по кожній ознаці в кожному кластері.
    Повертає список словників (зручно для Jinja2).
    """
    summary_df = df_with_clusters.groupby("cluster")[feature_cols].agg(
        ["mean", "min", "max"]
    )

    summary_flat = []
    for cluster_id in summary_df.index:
        for feature in feature_cols:
            stats = summary_df.loc[cluster_id, feature]
            summary_flat.append(
                {
                    "cluster": int(cluster_id),
                    "feature": feature,
                    "mean": float(round(stats["mean"], 2)),
                    "min": float(round(stats["min"], 2)),
                    "max": float(round(stats["max"], 2)),
                }
            )
    return summary_flat


@app.route("/", methods=["GET"])
def index():
    """Початкова сторінка."""
    model_exists = os.path.exists(MODEL_PATH)
    return render_template("index.html", model_exists=model_exists)


@app.route("/cluster", methods=["POST"])
def cluster():
    """
    Режим НАВЧАННЯ: завантаження CSV (або демо-даних), навчання нової моделі,
    збереження моделі на диск, візуалізація результатів.
    """
    error_message = None
    plot_data_json = None
    summary_records = None
    sample_rows_html = None
    used_demo = False
    model_saved = False
    mode = "train"

    # Кількість кластерів
    try:
        n_clusters = int(request.form.get("n_clusters", "4"))
    except ValueError:
        n_clusters = 4

    file = request.files.get("data_file")

    # Завантаження даних
    if file and file.filename:
        try:
            df = pd.read_csv(file)
        except Exception as exc:
            error_message = (
                f"Не вдалося прочитати CSV-файл. Перевірте формат. "
                f"Деталі: {exc}"
            )
            return render_template(
                "index.html",
                error_message=error_message,
                mode=mode,
                model_exists=os.path.exists(MODEL_PATH),
            )
    else:
        # Якщо файл не вказано – використовуємо демонстраційні дані
        df = generate_demo_data()
        used_demo = True

    try:
        # Підготовка даних
        X_scaled, pca_2d, feature_cols, scaler, pca = prepare_data(df)

        # Навчання K-means
        labels, model = run_kmeans(X_scaled, n_clusters=n_clusters)

        # Додаємо колонку з кластером
        df_with_clusters = df.copy()
        df_with_clusters["cluster"] = labels

        # Дані для графіка (з е-commerce-показниками для tooltip)
        plot_data = {
            "x": pca_2d[:, 0].tolist(),
            "y": pca_2d[:, 1].tolist(),
            "cluster": labels.tolist(),
            "customer_id": (
                df_with_clusters["CustomerID"].tolist()
                if "CustomerID" in df_with_clusters.columns
                else list(range(1, len(df_with_clusters) + 1))
            ),
            "recency": (
                df_with_clusters["RecencyDays"].tolist()
                if "RecencyDays" in df_with_clusters.columns
                else None
            ),
            "frequency": (
                df_with_clusters["Frequency"].tolist()
                if "Frequency" in df_with_clusters.columns
                else None
            ),
            "monetary": (
                df_with_clusters["Monetary"].tolist()
                if "Monetary" in df_with_clusters.columns
                else None
            ),
            "tenure": (
                df_with_clusters["TenureDays"].tolist()
                if "TenureDays" in df_with_clusters.columns
                else None
            ),
        }
        plot_data_json = json.dumps(plot_data)

        # Агреговані характеристики сегментів
        summary_records = build_summary(df_with_clusters, feature_cols)

        # Фрагмент таблиці (перші 10 записів)
        sample_rows_html = (
            df_with_clusters.head(10)
            .to_html(classes="table table-striped table-sm", index=False)
        )

        # Збереження моделі
        ensure_models_dir()
        model_bundle = {
            "model_type": "kmeans",
            "n_clusters": n_clusters,
            "model": model,
            "scaler": scaler,
            "pca": pca,
            "feature_cols": feature_cols,
        }
        joblib.dump(model_bundle, MODEL_PATH)
        model_saved = True

    except Exception as exc:
        error_message = f"Помилка при обробці або кластеризації даних: {exc}"

    return render_template(
        "index.html",
        error_message=error_message,
        plot_data_json=plot_data_json,
        summary_records=summary_records,
        sample_rows_html=sample_rows_html,
        used_demo=used_demo,
        n_clusters=n_clusters,
        mode=mode,
        model_saved=model_saved,
        model_exists=os.path.exists(MODEL_PATH),
    )


@app.route("/predict", methods=["POST"])
def predict():
    """
    Режим ЗАСТОСУВАННЯ збереженої моделі:
    завантаження нового CSV, застосування вже навченої моделі,
    візуалізація результатів.
    """
    error_message = None
    plot_data_json = None
    summary_records = None
    sample_rows_html = None
    mode = "predict"

    # Читаємо файл з форми
    file = request.files.get("data_file_predict")
    if not file or not file.filename:
        error_message = "Будь ласка, оберіть CSV-файл для застосування збереженої моделі."
        return render_template(
            "index.html",
            error_message=error_message,
            mode=mode,
            model_exists=os.path.exists(MODEL_PATH),
        )

    # Перевіряємо, чи є збережена модель
    if not os.path.exists(MODEL_PATH):
        error_message = "Збережена модель відсутня. Спочатку навчіть модель у верхній формі."
        return render_template(
            "index.html",
            error_message=error_message,
            mode=mode,
            model_exists=False,
        )

    try:
        df = pd.read_csv(file)
    except Exception as exc:
        error_message = (
            f"Не вдалося прочитати CSV-файл для прогнозу. Перевірте формат. "
            f"Деталі: {exc}"
        )
        return render_template(
            "index.html",
            error_message=error_message,
            mode=mode,
            model_exists=os.path.exists(MODEL_PATH),
        )

    try:
        # Завантажуємо модель
        model_bundle = joblib.load(MODEL_PATH)
        model = model_bundle["model"]
        scaler = model_bundle["scaler"]
        pca = model_bundle["pca"]
        feature_cols = model_bundle["feature_cols"]

        # Перевіряємо, що всі потрібні ознаки є в нових даних
        missing_features = [f for f in feature_cols if f not in df.columns]
        if missing_features:
            raise ValueError(
                f"У новому файлі відсутні ознаки, очікувані моделлю: {missing_features}. "
                f"Переконайтесь, що структура даних збігається з навчальною вибіркою."
            )

        X = df[feature_cols].values
        X_scaled = scaler.transform(X)
        pca_2d = pca.transform(X_scaled)

        labels = model.predict(X_scaled)

        df_with_clusters = df.copy()
        df_with_clusters["cluster"] = labels

        # Дані для графіка
        plot_data = {
            "x": pca_2d[:, 0].tolist(),
            "y": pca_2d[:, 1].tolist(),
            "cluster": labels.tolist(),
            "customer_id": (
                df_with_clusters["CustomerID"].tolist()
                if "CustomerID" in df_with_clusters.columns
                else list(range(1, len(df_with_clusters) + 1))
            ),
            "recency": (
                df_with_clusters["RecencyDays"].tolist()
                if "RecencyDays" in df_with_clusters.columns
                else None
            ),
            "frequency": (
                df_with_clusters["Frequency"].tolist()
                if "Frequency" in df_with_clusters.columns
                else None
            ),
            "monetary": (
                df_with_clusters["Monetary"].tolist()
                if "Monetary" in df_with_clusters.columns
                else None
            ),
            "tenure": (
                df_with_clusters["TenureDays"].tolist()
                if "TenureDays" in df_with_clusters.columns
                else None
            ),
        }
        plot_data_json = json.dumps(plot_data)

        # Агреговані характеристики
        summary_records = build_summary(df_with_clusters, feature_cols)

        # Фрагмент таблиці
        sample_rows_html = (
            df_with_clusters.head(10)
            .to_html(classes="table table-striped table-sm", index=False)
        )

    except Exception as exc:
        error_message = f"Помилка при застосуванні збереженої моделі: {exc}"

    return render_template(
        "index.html",
        error_message=error_message,
        plot_data_json=plot_data_json,
        summary_records=summary_records,
        sample_rows_html=sample_rows_html,
        mode=mode,
        model_exists=os.path.exists(MODEL_PATH),
    )


if __name__ == "__main__":
    app.run(debug=True)
