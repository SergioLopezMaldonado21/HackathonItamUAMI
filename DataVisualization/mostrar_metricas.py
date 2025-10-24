import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_auc_score, ConfusionMatrixDisplay

def mostrar_metricas(y_val, y_proba, dataset_name):
    # Convertir probabilidades en etiquetas binarias
    y_pred = (y_proba >= 0.5).astype(int)
    
    # Matriz de confusión
    cm = confusion_matrix(y_val, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Métricas básicas
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    acc = (tp + tn) / (tp + tn + fp + fn)

    # AUC con probabilidades continuas
    auc = roc_auc_score(y_val, y_pred)

    # Mostrar resultados
    print(f"\n--- {dataset_name} ---")
    print(cm)
    print(f"PPV (Precision): {ppv:.3f}")
    print(f"FPR (False Positive Rate): {fpr:.3f}")
    print(f"Accuracy: {acc:.3f}")
    print(f"AUC: {auc:.3f}")

    # Gráfico
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Matriz de Confusión — {dataset_name}")
    plt.show()
