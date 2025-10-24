# --- 1. Paquetes ---
if(!require("pacman")) { install.packages("pacman") }

pacman::p_load(tidyverse, readr, broom)

# --- 2. Cargar Datos ---
tryCatch({
  # Cargar el archivo con jugadores y PCA
  df_pca <- read_csv("dataframe_pca_con_jugadores_R.csv")
  
  # --- 3. Analizar 'rol_dominante' ---
  print("--- Conteo de valores en 'rol_dominante' ---")
  print(table(df_pca$rol_dominante, useNA = "ifany"))
  
  # --- 4. Preparar Datos para Clustering ---
  df_clean <- df_pca %>%
    filter(!is.na(rol_dominante))
  
  filas_quitadas <- nrow(df_pca) - nrow(df_clean)
  print(paste("Se usarán", nrow(df_clean), "filas para clustering (se quitaron", filas_quitadas, "filas con 'rol_dominante' nulo)."))
  
  features_pca <- df_clean %>%
    select(starts_with("PC"))
  
  print(paste("Se usarán", ncol(features_pca), "columnas de PCA como features."))
  
  
  # --- 5. Método del Codo (Elbow Method) ---
  
  set.seed(42)
  print("Calculando la inercia para el Método del Codo (k=1 a 10)...")
  
  # *** CORRECCIÓN AQUÍ ***
  # Se corrigió la lógica para crear la tabla de inercia
  inertia_df <- map_df(1:10, ~ {
    k_fit <- kmeans(features_pca, centers = .x, nstart = 10)
    # glance() nos da la inercia (tot.withinss)
    glance(k_fit)
  }) %>%
    # 1. Añadimos el 'k' (número de cluster)
    mutate(k = 1:10) %>%
    # 2. Seleccionamos solo las columnas que necesitamos
    select(k, tot.withinss) 
  
  
  # Graficar el codo (esta parte ya estaba bien, pero fallaba sin la tabla)
  elbow_plot <- ggplot(inertia_df, aes(x = k, y = tot.withinss)) +
    geom_line(linetype = "dashed", color = "blue") +
    geom_point(color = "blue", size = 3) +
    labs(
      title = "Método del Codo (Elbow Method) en R",
      x = "Número de Clusters (k)",
      y = "Inercia (Suma de distancias al cuadrado)"
    ) +
    scale_x_continuous(breaks = 1:10) +
    theme_minimal()
  
  ggsave("kmeans_elbow_plot_R.png", elbow_plot)
  print("Gráfico del método del codo guardado como 'kmeans_elbow_plot_R.png'")
  
  
  # --- 6. Ejecutar K-Means Final (k=4) ---
  print("Ejecutando K-Means final con k=4...")
  set.seed(42) # De nuevo, para reproducibilidad
  
  k_final <- kmeans(features_pca, centers = 4, nstart = 25) 
  
  # Añadir la asignación de clusters al dataframe
  df_con_clusters <- augment(k_final, df_clean)
  
  # Renombrar ".cluster" a "cluster"
  df_con_clusters <- df_con_clusters %>%
    rename(cluster = .cluster)
  
  print("Asignación de clusters completada.")
  
  
  # --- 7. Crear y mostrar la Tabla de Cruce (Crosstab) ---
  print("--- Tabla de Cruce: Rol Dominante vs. Cluster (K-Means) ---")
  
  crosstab <- table(df_con_clusters$rol_dominante, df_con_clusters$cluster)
  print(crosstab)
  
  
  # --- 8. Interpretar los Clusters ---
  print("--- Interpretación: Rol más común por Cluster ---")
  
  crosstab_df <- as.data.frame(crosstab)
  colnames(crosstab_df) <- c("rol_dominante", "cluster", "conteo")
  
  cluster_interpretacion <- crosstab_df %>%
    group_by(cluster) %>%
    slice_max(order_by = conteo, n = 1) %>%
    mutate(
      cluster_total = sum(crosstab_df[crosstab_df$cluster == cluster, ]$conteo),
      pureza = (conteo / cluster_total) * 100
    )
  
  for(i in 1:nrow(cluster_interpretacion)) {
    fila <- cluster_interpretacion[i, ]
    print(paste0(
      "Cluster ", fila$cluster, 
      ": Es ", round(fila$pureza, 1), "% '", fila$rol_dominante, 
      "' (", fila$conteo, " de ", fila$cluster_total, " jugadores)"
    ))
  }
  
  # --- 9. Guardar el archivo final ---
  output_filename <- 'dataframe_pca_con_clusters_R.csv'
  write_csv(df_con_clusters, output_filename)
  
  print(paste("\n¡Éxito! El DataFrame con los clusters asignados se ha guardado como:", output_filename))
  
}, error = function(e) {
  print(paste("Ocurrió un error:", e$message))
  if(grepl("cannot open file 'dataframe_pca_con_jugadores_R.csv'", e$message)) {
    print("Error: No se encontró 'dataframe_pca_con_jugadores_R.csv'.")
    print("Asegúrate de que el archivo esté en tu directorio de trabajo.")
    print(paste("Tu directorio de trabajo actual es:", getwd()))
  }
})
# --- 10. Separar y Guardar los 4 Clusters para tu compañero ---

print("\n--- Separando DataFrames por cluster ---")

# Filtrar por el Cluster 1
df_cluster_1 <- df_con_clusters %>%
  filter(cluster == 1)

# Filtrar por el Cluster 2
df_cluster_2 <- df_con_clusters %>%
  filter(cluster == 2)

# Filtrar por el Cluster 3
df_cluster_3 <- df_con_clusters %>%
  filter(cluster == 3)

# Filtrar por el Cluster 4
df_cluster_4 <- df_con_clusters %>%
  filter(cluster == 4)

# --- Guardar los 4 archivos CSV ---

# ¡OJO! Revisa el output de la "Sección 8" en tu consola 
# para saber qué es cada cluster y nombrar bien tus archivos.
# Por ejemplo, si el Cluster 1 son los Porteros, guárdalo como "cluster_porteros.csv"

write_csv(df_cluster_1, "cluster_1_jugadores.csv")
write_csv(df_cluster_2, "cluster_2_jugadores.csv")
write_csv(df_cluster_3, "cluster_3_jugadores.csv")
write_csv(df_cluster_4, "cluster_4_jugadores.csv")

print("¡Éxito! Se han guardado 4 archivos CSV separados.")
print(paste("cluster_1_jugadores.csv tiene", nrow(df_cluster_1), "jugadores."))
print(paste("cluster_2_jugadores.csv tiene", nrow(df_cluster_2), "jugadores."))
print(paste("cluster_3_jugadores.csv tiene", nrow(df_cluster_3), "jugadores."))
print(paste("cluster_4_jugadores.csv tiene", nrow(df_cluster_4), "jugadores."))
