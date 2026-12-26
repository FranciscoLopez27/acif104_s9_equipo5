# Priorización de brotes de ETA: predicción del diagnóstico específico

Proyecto del curso **Aprendizaje de Máquinas (ACIF104)**, Universidad Andrés Bello. Equipo 5: Sandro Pizarro y Francisco López.

Sistema que estima, **al momento de la notificación**, la probabilidad de que un brote de enfermedad transmitida por alimentos (ETA) llegue a **diagnóstico específico** (agente identificado), como apoyo a la priorización de la investigación en las SEREMI de Salud.

- **Aplicación:** https://priorizacion-eta.streamlit.app (Streamlit Community Cloud)
- **Datos:** base de brotes de ETA 2011–2025 por comuna del DEIS, Ministerio de Salud de Chile (16.856 brotes, 41 variables), en `data/`.
- **Modelo:** Random Forest con ponderación de clases y calibración de Platt.

## Resultados principales

**Modelo de evaluación** (entrenado con 2012–2022, evaluado con brotes no vistos de 2023–2025; 4.493 brotes, 17,7% con diagnóstico específico):

| Modelo | AUC-PR (IC 95%) | Exhaustividad | Precisión |
|---|---|---|---|
| **Random Forest (ponderación de clases)** | **0,499 (0,467–0,537)** | **0,715** | **0,429** |
| Gradient boosting (sin balanceo) | 0,490 (0,457–0,529) | 0,716 | 0,386 |
| Transformer tabular ajustado (promedio de 5 semillas) | 0,485 (0,452–0,522) | 0,585 | 0,399 |
| MLP refinado (promedio de 5 semillas) | 0,460 (0,426–0,496) | 0,458 | 0,408 |
| Regresión logística (ponderación) | 0,422 (0,394–0,459) | 0,802 | 0,356 |

Línea base del AUC-PR: 0,177. La **calibración de Platt** baja el puntaje de Brier de 0,129 a 0,114 y la probabilidad media de 0,296 a 0,187 (proporción real: 0,177), sin cambiar el orden de los brotes.

**Modelo de producción** (el que usa la aplicación): mismo procedimiento, entrenado con 2012–2025. En la validación cruzada temporal 2019–2025 obtiene un puntaje de Brier de 0,117; su umbral es 0,215.

**Comparación de redes:** con la misma búsqueda para las tres (32 configuraciones × 3 semillas), el Transformer tabular pasa de 0,572 a 0,615 en validación y es la mejor red, pero no supera al Random Forest: la diferencia en la validación cruzada temporal (0,521 frente a 0,542) no es concluyente.

**Umbral con margen (v1.1):** el umbral apunta a una exhaustividad de 0,75, cinco puntos sobre la meta de RNF05 (0,70), para absorber la variación entre años. En la validación cruzada 2019–2025 los años que cumplen la meta pasan de 3 a 6 de 7 (solo 2019 queda en 0,68), con una pérdida de precisión de 0,467 a 0,438.

**Usuarios concurrentes:** con 50 usuarios en uso normal, el 95% de las predicciones con SHAP tarda menos de 1 segundo y no hay errores (equipo de 2 núcleos). Si todos envían a la vez y sin pausas, se cumple la meta de 2 segundos hasta 2 usuarios. Detalle en `results/tablas/05_prueba_carga*.csv`.

## Estructura del repositorio

```
acif104_s9_equipo5/
├── data/                     Base de datos del DEIS (Excel) y su descripción
├── src/                      BACKEND: código reutilizable (ver src/README.md)
├── app/                      FRONTEND: aplicación en Streamlit (ver app/README.md)
├── scripts/
│   ├── entrenar_modelo.py    Reentrena el modelo de producción y guarda el artefacto
│   ├── evaluar_prueba.py     Reproduce la evaluación en prueba y la compara con las tablas publicadas
│   └── prueba_carga.py       Prueba de carga con usuarios concurrentes
├── modelos/
│   ├── modelo_v1_1.joblib    Modelo de producción con umbral con margen (el que carga la aplicación)
│   └── modelo_v1.joblib      Versión anterior (v1.0, umbral sin margen)
├── notebooks/
│   ├── 01_analisis_exploratorio.ipynb       Completitud, correctitud, atípicos, tendencias y partición
│   ├── 02_modelos_iniciales.ipynb           3 técnicas de ML y 3 redes × 4 escenarios de balanceo
│   ├── 03_refinamiento_y_evaluacion.ipynb   Semillas, IC, refinamiento del MLP, umbral, prueba, región, sesgo, SHAP
│   ├── 04_calibracion_y_modelo_final.ipynb  Calibración y modelo de producción
│   └── 05_busqueda_redes_y_umbral.ipynb     Ajuste equivalente de las tres redes y umbral con margen
├── results/
│   ├── figuras/              Figuras generadas por los notebooks (PNG)
│   └── tablas/               Tablas generadas por los notebooks (CSV, prefijo = notebook)
├── .streamlit/config.toml    Tema de la aplicación
└── requirements.txt          Dependencias de los notebooks (versiones exactas)
```

## Instalación

Requiere **Python 3.13** (la versión de Google Colab con que se obtuvieron los resultados).

```bash
git clone https://github.com/FranciscoLopez27/acif104_s9_equipo5.git
cd acif104_s9_equipo5
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
pip install -r requirements.txt          # notebooks y script de entrenamiento
pip install -r app/requirements.txt      # aplicación
```

**GPU (opcional):** las redes del notebook 02 se entrenaron con PyTorch 2.14.1 con CUDA 13.0 (GPU T4 de Colab). En Linux, `pip install torch==2.14.1` instala la versión con CUDA; en Windows, seguir las instrucciones de https://pytorch.org/get-started/locally/. Sin GPU, las redes se entrenan en CPU, más lento: así se ejecutaron los notebooks 03 y 05.

## Ejecución

### 1. Notebooks (entrenamiento, validación y evaluación)

Se ejecutan **en orden** (01 → 05); cada uno guarda sus figuras y tablas en `results/`.

- **Google Colab (recomendado):** Archivo → Abrir cuaderno → GitHub → `FranciscoLopez27/acif104_s9_equipo5`. Usar **GPU T4** para el notebook 02; los notebooks 03 y 05 también corren en CPU. La primera celda clona el repositorio e instala lo que falta.
- **Local (VS Code o Jupyter):** abrir los notebooks con el kernel del entorno `.venv`. La primera celda detecta el entorno local.

| Notebook | Tiempo aproximado |
|---|---|
| 01 Análisis exploratorio | < 1 minuto |
| 02 Modelos iniciales | 5–10 minutos (GPU T4) |
| 03 Refinamiento y evaluación | 20–30 minutos (CPU de 2 núcleos o GPU T4) |
| 04 Calibración y modelo final | 2–3 minutos (no necesita GPU) |
| 05 Búsqueda de las redes y umbral | Cerca de 2 horas (CPU de 2 núcleos). Guarda cada entrenamiento y, si se interrumpe, continúa donde quedó |

### 2. Reproducir la evaluación en prueba

```bash
python scripts/evaluar_prueba.py              # técnicas de ML, cerca de 1 minuto, sin GPU
python scripts/evaluar_prueba.py --con-redes  # agrega el MLP refinado y el Transformer ajustado (cerca de 40 minutos en CPU)
```

Recalcula los umbrales, reentrena con 2012–2022, evalúa 2023–2025 (total, por año y por región) y compara cada cifra con las tablas de `results/tablas`. Termina con «la evaluación se reproduce» o indica qué tabla no coincide. La salida de una ejecución en un segundo equipo, con otro tipo de procesador, está en `results/verificacion_reproducibilidad.txt`.

### 3. Reentrenar el modelo de producción (despliegue)

```bash
python scripts/entrenar_modelo.py                         # todos los años de data/, guarda modelos/modelo_v1_1.joblib
python scripts/entrenar_modelo.py --version 1.2 --salida modelos/modelo_v1_2.joblib
```

Para el reentrenamiento anual: reemplazar el Excel de `data/` por la nueva base del DEIS y ejecutar el script. Muestra el desempeño de cada año en la validación cruzada temporal y avisa los años bajo la meta de exhaustividad.

### 4. Prueba de carga

```bash
python scripts/prueba_carga.py                                                   # ráfaga: el peor caso
python scripts/prueba_carga.py --usuarios 10 25 50 --solicitudes 2 --pausa 60 --tabla 05_prueba_carga_uso_normal
```

Usa una base SQLite temporal: no escribe en la base de la aplicación.

### 5. Aplicación

```bash
streamlit run app/app.py
```

Se abre en http://localhost:8501. Sin configuración adicional, los registros se guardan en un archivo SQLite local (`datos_app/registro.db`). Las instrucciones para usar PostgreSQL y para publicar en Streamlit Community Cloud están en [`app/README.md`](app/README.md).

## Reproducibilidad

- Versiones exactas en `requirements.txt` y `app/requirements.txt`. El modelo debe cargarse con **scikit-learn 1.6.1**, la versión con que se guardó.
- Semilla fija (`SEMILLA = 42` en `src/config.py`); los experimentos de solidez usan 5 semillas.
- Partición temporal: entrenamiento 2012–2020, validación 2021–2022 y prueba 2023–2025. Toda transformación (codificación, imputación, agrupación de categorías, tasa histórica regional) se ajusta solo con años anteriores.
- Los modelos de ML se reproducen exactamente. Las redes varían según el equipo (hasta 0,012 en el AUC-PR medio de cinco semillas entre la GPU T4 y la CPU), sin cambiar las conclusiones. Las tablas `03_*` y `05_*` corresponden a la ejecución en CPU guardada en los notebooks.

## Equipo y distribución del trabajo

| Integrante | Responsabilidades principales |
|---|---|
| **Sandro Pizarro** | Análisis exploratorio (notebook 01); partición temporal y técnicas de balanceo (`src/balanceo.py`); arquitecturas de aprendizaje profundo en PyTorch (`src/redes.py`); convergencia y refinamiento del MLP; búsqueda equivalente de las otras dos redes (notebook 05); umbral con margen y modelo v1.1; prueba de carga y script de evaluación en prueba; verificación de la reproducibilidad en otro equipo; revisión de bibliografía, formato y README; SHAP, dos escenarios regionales, sesgo de selección y desempeño por región; panel histórico, monitoreo y página informativa de la aplicación; base PostgreSQL y publicación en Streamlit Community Cloud. |
| **Francisco López** | Limpieza, variables derivadas y tasa histórica regional (`src/datos.py`); técnicas de aprendizaje automático y búsqueda de hiperparámetros; solidez con cinco semillas e intervalos de confianza; umbral con validación cruzada temporal y prueba 2023–2025; calibración de Platt y modelo de producción (notebook 04); formulario, resultado con SHAP y registro de la aplicación; script de reentrenamiento, README y versiones fijas; publicación del modelo v1.1 y prueba de la aplicación publicada. |
| **Ambos** | Problemática, requisitos e informes de cada entrega. |

El detalle de tareas, plazos y responsables está en el plan de trabajo del informe final. La mayor parte de los archivos se subió al repositorio desde la cuenta de Francisco (Google Colab y carga web), por lo que el historial de commits no refleja por sí solo la autoría de cada parte.

## Fuente de los datos

Departamento de Estadísticas e Información de Salud. (2026). *Base de datos de brotes de enfermedades transmitidas por alimentos (ETA) 2011–2025, por comuna* [Conjunto de datos]. Ministerio de Salud de Chile. http://epi.minsal.cl/brotes-eta-basedatos/

Los datos son públicos y no contienen información personal.
