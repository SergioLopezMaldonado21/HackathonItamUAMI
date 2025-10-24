# augment_tuner.py
"""
Módulo de augmentación de datos y búsqueda de parámetros
para datasets binarios (clasificación 0/1).

Incluye:
- synthetic_augmentation_adaptive()
- eval_with_params()
- random_search_augmentation()
"""

import numpy as np
import pandas as pd
from scipy.stats import iqr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.utils import resample
import warnings
warnings.filterwarnings("ignore")


def sample_dataset_by_class(df, label_col="clasificacion", fraction=0.7, random_state=42):
    """
    Muestra aleatoriamente una fracción balanceada del dataset.
    Usa como referencia la clase con menor cantidad de ejemplos,
    y toma el mismo número (fracción * clase_menor) de cada clase.

    Parámetros:
    -----------
    df : pd.DataFrame
        Dataset original.
    label_col : str
        Columna con las etiquetas de clase.
    fraction : float
        Fracción de la clase menor a muestrear (0–1).
    random_state : int
        Semilla aleatoria para reproducibilidad.

    Retorna:
    --------
    df_sampled : pd.DataFrame
        Dataset balanceado y muestreado.
    """

    # 1️⃣ Distribución por clase
    class_counts = df[label_col].value_counts().sort_index()
    min_class = class_counts.idxmin()
    min_count = class_counts.min()

    print(f"Distribución original: {dict(class_counts)}")
    print(f"Clase minoritaria: {min_class} ({min_count} muestras)")

    # 2️⃣ Calcular número objetivo por clase
    n_target = int(min_count * fraction)
    if n_target < 1:
        raise ValueError("⚠️ La fracción es demasiado pequeña, no se puede muestrear ninguna muestra.")

    print(f"Tomando {n_target} ejemplos por clase ({fraction*100:.0f}% de la clase menor).")

    # 3️⃣ Muestrear por clase
    dfs = []
    for label in class_counts.index:
        df_class = df[df[label_col] == label]
        df_sampled = resample(
            df_class,
            replace=False,
            n_samples=min(n_target, len(df_class)),
            random_state=random_state
        )
        dfs.append(df_sampled)

    # 4️⃣ Combinar y mezclar
    df_sampled = pd.concat(dfs, ignore_index=True).sample(frac=1, random_state=random_state).reset_index(drop=True)

    # 5️⃣ Mostrar distribución final
    print("Distribución después del muestreo:")
    print(df_sampled[label_col].value_counts())

    return df_sampled
# ========= Función de augmentación (híbrida + escala de ruido) =========


def synthetic_augmentation_adaptive(
    df, label_col="clasificacion", factor=2, percentile=25, balance_weight=0.7,
    noise_scale=1.0, mode="hybrid"
):
    """
    noise_scale: multiplica la intensidad del ruido (gaussiano y uniforme local)
    """
    # --- Métricas por columna (solo PC*)
    metrics = []
    pc_cols = [c for c in df.columns if c.startswith("PC")]
    for c in pc_cols:
        col = df[c].dropna()
        mad = (col - col.median()).abs().mean()
        iqr_val = iqr(col)
        rel_disp = mad / (iqr_val + 1e-9)
        x_min, x_max, x_mean = col.min(), col.max(), col.mean()
        L = (x_mean - x_min) / (x_max - x_min + 1e-9)
        R = (x_max - x_mean) / (x_max - x_min + 1e-9)
        centricity = abs(L - R)
        hybrid = balance_weight * rel_disp + (1 - balance_weight) * centricity
        metrics.append((c, mad, iqr_val, rel_disp, L, R, centricity, hybrid))

    disp_df = pd.DataFrame(
        metrics, columns=["col","mad","iqr","rel_disp","L","R","centricity","hybrid_score"]
    ).set_index("col")

    stability_threshold = np.percentile(disp_df["hybrid_score"], percentile)
    stable_cols   = disp_df.index[disp_df["hybrid_score"] <= stability_threshold].tolist()
    unstable_cols = disp_df.index[disp_df["hybrid_score"] >  stability_threshold].tolist()

    augmented_rows = []

    # --- Augmentación por clase
    for label in df[label_col].unique():
        subset = df[df[label_col] == label].copy()
        for _ in range(factor):
            syn = subset.copy()

                # Estables → uniforme global (exploratorio)
            for c in stable_cols:
                lo, hi = subset[c].min(), subset[c].max()
                # mezcla para no romper del todo la estructura
                u = np.random.uniform(lo, hi, size=len(subset))
                syn[c] = 0.5*syn[c].values + 0.5*u  # mezcla 50/50
                # intensificar con noise_scale vía mezcla adicional hacia u
                if noise_scale != 1.0:
                    syn[c] = (1 - 0.5*(noise_scale-1)/(noise_scale)) * syn[c].values + \
                                (0.5*(noise_scale-1)/noise_scale) * np.random.uniform(lo, hi, size=len(subset))


            # Inestables → gaussiano local (realista)
            for c in unstable_cols:
                std = subset[c].std()
                noise = np.random.normal(0, std * noise_scale, size=len(subset))
                syn[c] = syn[c] + noise

            augmented_rows.append(syn)

    df_aug = pd.concat([df] + augmented_rows, ignore_index=True)
    return df_aug, stable_cols, disp_df

# ========= Función utilitaria para entrenar, medir AUC y similitud =========
def eval_with_params(df, label_col, params, random_state=42, return_model=False):
    """
    Evalúa un modelo de regresión logística usando los parámetros dados.
    Devuelve AUC, similitud, modelo, scaler, dataset aumentado y predicciones binarias.
    """

    # 1️⃣ Generar el dataset aumentado con los parámetros de AMES
    df_aug, _, _ = synthetic_augmentation_adaptive(
        df,
        label_col=label_col,
        factor=params["factor"],
        percentile=params["percentile"],
        balance_weight=params["balance_weight"],
        noise_scale=params["noise_scale"],
        mode=params["mode"]
    )

    # 2️⃣ Preparar características y etiquetas
    X = df_aug[[c for c in df_aug.columns if c.startswith("PC")]].copy()
    y = df_aug[label_col].copy()

    # División estratificada
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=random_state
    )

    # 3️⃣ Escalar las características
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)

    # 4️⃣ Entrenar modelo base
    clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=random_state
    )
    clf.fit(X_train_s, y_train)

    # 5️⃣ Predicciones y métricas
    y_proba = clf.predict_proba(X_val_s)[:, 1]
    y_pred  = (y_proba >= 0.5).astype(int)  # Umbral estándar 0.5
    auc   = roc_auc_score(y_val, y_proba)

    # Similaridad coseno entre los embeddings train/val
    sim_mat = cosine_similarity(X_train_s, X_val_s)
    sim_max = sim_mat.max()

    # 6️⃣ Devolver los resultados
    if return_model:
        return auc, sim_max, clf, scaler, df_aug, X_val, y_val, y_pred, y_proba
    return auc, sim_max

def random_search_augmentation(
    df,
    label_col="clasificacion",
    n_trials=40,
    alpha=0.35,
    random_state=42,
    sensitivity = 0.1,
    stop_auc=0.95,
    stop_sim=0.85,
    adaptive=True,
    base_momentum=0.5
):
    """
    Búsqueda adaptativa con memoria dinámica (usa √n pasos previos).
    Ajusta los parámetros en la dirección promedio de mejora reciente.
    """

    rng = np.random.default_rng(random_state)
    best_combo = {"score": -np.inf, "auc": None, "sim": None, "params": None}
    best_auc   = {"auc": -np.inf, "sim": None, "params": None}
    history = []
    param_history = []  # almacenará parámetros previos

     # ======================================
# 🔁 Bucle principal GR-AMES (versión completa)
# ======================================

    for t in range(1, n_trials + 1):
        # ===== 1️⃣ Memoria dinámica √n =====
        k = int(np.clip(np.sqrt(t), 1, 10))
        recent = param_history[-k:] if len(param_history) >= 2 else []

        # ===== 2️⃣ Dirección promedio =====
        if len(recent) >= 2:
            diffs = np.diff(np.array([
                [h["percentile"], h["balance_weight"], h["noise_scale"], h["factor"]]
                for h in recent
            ]), axis=0)
            dir_p, dir_b, dir_n, dir_f = np.mean(diffs, axis=0)
        else:
            dir_p, dir_b, dir_n, dir_f = 0, 0, 0, 0

        # ===== 3️⃣ Momentum adaptativo =====
        momentum = base_momentum * (1 - np.exp(-0.1 * t))


        # 🔹 Inicialización segura (evita error en primeras iteraciones)
        if t == 1:
            auc, sim_max = 0.0, 1.0

        # ===== 5️⃣ Generar nuevos parámetros =====
        if best_combo["params"] is None or not adaptive:
            # 🔹 exploración aleatoria inicial
            params = {
                "percentile": int(rng.choice([20, 30, 40, 50, 60, 70, 80])),
                "balance_weight": float(rng.choice([0.5, 0.6, 0.7, 0.8, 0.9])),
                "factor": int(rng.choice([2, 3, 4])),
                "noise_scale": float(rng.choice([0.8, 1.0, 1.2, 1.5, 2.0])),
                "mode": "hybrid",
            }
        else:
            # 🔹 ajuste adaptativo con dirección + momentum + meta
            prev = best_combo["params"].copy()
            params = {
                "percentile": int(np.clip(
                    prev["percentile"] + momentum * dir_p +  rng.choice([-1, 0, 1]) * 10,
                    20, 80
                )),
                "balance_weight": float(np.clip(
                    prev["balance_weight"] + momentum * dir_b +   rng.uniform(-0.1, 0.1),
                    0.5, 0.9
                )),
                "factor": int(np.clip(
                    prev["factor"] + momentum * dir_f + rng.choice([-1, 0, 1]),
                    2, 8
                )),
                "noise_scale": float(np.clip(
                    prev["noise_scale"] + momentum * dir_n +  rng.uniform(-0.2, 0.3),
                    0.8, 2.0
                )),
                "mode": "hybrid",
            }

        # ===== 6️⃣ Evaluar modelo =====
        auc, sim_max = eval_with_params(df, label_col, params, random_state=random_state)
        score = auc - alpha * sim_max

        # ===== 7️⃣ Registrar historial =====
        history.append({"iter": t, "auc": auc, "sim": sim_max, "score": score, **params})
        param_history.append(params)

        # ===== 8️⃣ Actualizar mejores resultados =====
        # ===== 8️⃣ Actualizar mejores resultados según cercanía al goal =====
        lambda_goal_weight = 1.0  # pondera la importancia del término de similitud

        # Distancia actual al objetivo
        dist_to_goal = np.sqrt(
            (auc - stop_auc)**2 + lambda_goal_weight * (sim_max - stop_sim)**2
        )

        # Distancia previa del mejor combo al objetivo (si existe)
        if best_combo["auc"] is not None and best_combo["sim"] is not None:
            best_dist = np.sqrt(
                (best_combo["auc"] - stop_auc)**2 +
                lambda_goal_weight * (best_combo["sim"] - stop_sim)**2
            )
        else:
            best_dist = np.inf

        # Actualizar si estamos más cerca del objetivo
        if dist_to_goal < best_dist:
            best_combo = {
                "score": score,
                "auc": auc,
                "sim": sim_max,
                "params": params,
                "dist_to_goal": dist_to_goal
            }

        # Aún guardamos el mejor AUC puro como referencia secundaria
        if auc > best_auc["auc"]:
            best_auc = {"auc": auc, "sim": sim_max, "params": params}


        # ===== 9️⃣ Mostrar progreso =====
        print(f"[{t:03d}/{n_trials}] AUC={auc:.3f} | Sim={sim_max:.3f} | Score={score:.3f} | "
            f"k={k} | Momentum={momentum:.2f} | Factor={params['factor']}")

        # ===== 🔟 Parada temprana =====
        if abs(auc - stop_auc) <= sensitivity and abs(sim_max - stop_sim) <= sensitivity:
            print(f"\n⏹ Parada temprana: AUC={abs(auc - stop_auc):.4f} ≤ {sensitivity}, "
                f"Sim={abs(sim_max - stop_sim):.4f} ≤ {sensitivity}")
            best_combo = {"score": score, "auc": auc, "sim": sim_max, "params": params}
            best_auc   = {"auc": auc, "sim": sim_max, "params": params}
            break
    


    print("\n🏁 Mejor por score (AUC - α·Sim):")
    print(f"   AUC={best_combo['auc']:.3f} | Sim={best_combo['sim']:.3f} | Score={best_combo['score']:.3f}")
    print(f"   Parámetros: {best_combo['params']}")
    print("🏆 Mejor AUC puro:")
    print(f"   AUC={best_auc['auc']:.3f} | Sim={best_auc['sim']:.3f} | Parámetros: {best_auc['params']}")

    return best_combo, best_auc, pd.DataFrame(history)
