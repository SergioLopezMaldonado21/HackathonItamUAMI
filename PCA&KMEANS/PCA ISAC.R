# --- 1. Paquetes ---
if(!require("pacman")) { install.packages("pacman") }

pacman::p_load(tidyverse, readr, recipes)

# --- 2. Cargar y Separar Datos ---
tryCatch({
  # Cargar el dataframe
  df_original <- read_csv("dfAllSeasons_limpio.csv")
  
  # Identificar columnas de texto (character)
  id_cols_text <- df_original %>%
    select(where(is.character)) %>%
    colnames()
  
  # Identificar columnas de fecha/hora por nombre
  id_cols_dttm <- c("player_season_most_recent_match")
  
  # Identificar columnas de ID numéricos
  id_cols_numeric <- c("player_id", "team_id", "competition_id", "season_id", "country_id")
  
  # Lista completa de columnas de identificación
  all_id_cols <- c(id_cols_text, id_cols_dttm, id_cols_numeric)
  
  # Separar los DataFrames
  df_identificadores <- df_original %>%
    select(all_of(all_id_cols))
  
  df_metricas <- df_original %>%
    select(-all_of(all_id_cols))
  
  print(paste("Columnas de métricas para PCA:", ncol(df_metricas)))
  
  
  # --- 3. Preprocesamiento con 'recipes' ---
  
  # Definir la "receta"
  pca_recipe <- recipe(~ ., data = df_metricas) %>%
    step_impute_median(all_numeric_predictors()) %>%
    step_zv(all_numeric_predictors()) %>%
    step_normalize(all_numeric_predictors())
  
  # Entrenar la receta
  print("Preparando receta de preprocesamiento (imputar y escalar)...")
  pca_recipe_prepped <- prep(pca_recipe, training = df_metricas)
  
  # Aplicar las transformaciones
  df_metricas_procesadas <- bake(pca_recipe_prepped, new_data = NULL)
  
  print("Datos listos para PCA (imputados y escalados).")
  
  
  # --- 4. Ejecutar PCA ---
  print("Ejecutando PCA...")
  pca_resultado <- prcomp(df_metricas_procesadas, center = FALSE, scale. = FALSE)
  
  
  # --- 5. Analizar Varianza y Elegir Componentes ---
  summary_pca <- summary(pca_resultado)
  varianza_acumulada <- summary_pca$importance["Cumulative Proportion", ]
  
  n_components_95 <- which(varianza_acumulada >= 0.95)[1]
  
  print(paste("Componentes necesarios para 95% de varianza:", n_components_95))
  
  # (Opcional) Guardar el gráfico de varianza (scree plot)
  df_varianza <- data.frame(
    Componente = 1:length(varianza_acumulada),
    Varianza_Acumulada = varianza_acumulada
  )
  
  # *** CORRECCIÓN AQUÍ ***
  # Movimos 'aes()' a los geoms específicos y usamos 'yintercept' / 'xintercept'
  grafico_pca <- ggplot(df_varianza) +
    geom_line(aes(x = Componente, y = Varianza_Acumulada), color = "blue") +
    geom_point(aes(x = Componente, y = Varianza_Acumulada), color = "blue") +
    geom_hline(yintercept = 0.95, linetype = "dashed", color = "red") + # <- Corregido
    geom_vline(xintercept = n_components_95, linetype = "dashed", color = "red") + # <- Corregido
    labs(
      title = "Varianza Explicada Acumulada (R)",
      x = "Número de Componentes", y = "Varianza Acumulada"
    ) +
    theme_minimal() +
    scale_x_continuous(limits = c(0, 100)) # Limitar eje X
  
  ggsave("pca_varianza_explicada_R.png", grafico_pca)
  print("Gráfico de varianza guardado como 'pca_varianza_explicada_R.png'")
  
  
  # --- 6. Crear DataFrame Final ---
  df_pca_scores <- as.data.frame(pca_resultado$x)
  
  # Seleccionar solo los componentes que queremos (hasta 95%)
  df_pca_final <- df_pca_scores %>%
    select(1:n_components_95)
  
  # Combinar los identificadores (jugador, equipo...) con los scores del PCA
  df_final_combinado <- bind_cols(df_identificadores, df_pca_final)
  
  print("--- Primeras filas del DataFrame final combinado ---")
  print(head(df_final_combinado))
  
  
  # --- 7. Guardar el Archivo ---
  output_filename <- "dataframe_pca_con_jugadores_R.csv"
  write_csv(df_final_combinado, output_filename)
  
  print(paste("¡Éxito! El DataFrame combinado se ha guardado como:", output_filename))
  
}, error = function(e) {
  print(paste("Ocurrió un error:", e$message))
  if(grepl("cannot open file 'dfAllSeasons_limpio.csv'", e$message)) {
    print("Error: No se encontró 'dfAllSeasons_limpio.csv'.")
    print("Asegúrate de que el archivo esté en tu directorio de trabajo.")
    print(paste("Tu directorio de trabajo actual es:", getwd()))
  }
})

