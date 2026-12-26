# Backend: módulos de Python

Código reutilizable por los notebooks, el script de entrenamiento y la aplicación. La misma función que prepara los datos de entrenamiento prepara cada brote nuevo, para que no haya diferencias entre el entrenamiento y el uso real.

| Módulo | Contenido | Lo usan |
|---|---|---|
| `config.py` | Rutas, semilla, listas de variables y estilo de gráficos | Todos |
| `datos.py` | Carga, limpieza, construcción de variables, tasa histórica regional, partición temporal y codificación | Notebooks, script, aplicación |
| `balanceo.py` | Sin balanceo, ponderación de clases, SMOTE-NC y submuestreo | Notebooks 02–04, script |
| `modelos_ml.py` | Regresión logística, Random Forest y gradient boosting | Notebooks 02–04, script |
| `redes.py` | MLP, MLP con *embeddings* y Transformer tabular (PyTorch), con parada temprana | Notebooks 02, 03 y 05 |
| `busqueda.py` | Búsqueda de hiperparámetros del MLP con *embeddings* y del Transformer tabular, con el mismo presupuesto del MLP | Notebook 05 |
| `evaluacion.py` | Métricas, umbral para una exhaustividad objetivo e intervalos de confianza por *bootstrap* | Notebooks, script |
| `calibracion.py` | Calibración de Platt e isotónica y error de calibración (ECE) | Notebook 04, script |
| `produccion.py` | Entrenamiento del modelo de producción, artefacto, preparación de un brote nuevo, predicción con dos escenarios y explicación SHAP en escala calibrada | Notebook 04, script, aplicación |
| `registro.py` | Registro de predicciones y resultados reales en PostgreSQL o SQLite, y métricas de monitoreo | Aplicación |

Ejemplo de uso:

```python
from src import produccion as PR

art = PR.cargar_artefacto()
entrada = {"fecha_notificacion": "2026-01-14", "fecha_ingestion": "2026-01-10", "incubacion": 1,
           "region": "Del bíobío", "comuna": "Concepción", "local_elaboracion": "Desconocido",
           "local_consumo": "Desconocido", "grandes_grupos": "Origen animal", "grupo": "Huevos y ovoproductos",
           "subagrupacion": "Huevos", "alimento": "Huevo pasteurizado, líquido, congelado, deshidratado"}
print(PR.predecir(PR.preparar_brote(entrada, art), art))
```
