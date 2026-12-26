# Frontend: aplicación en Streamlit

Interfaz para los profesionales de las SEREMI de Salud. Usa los módulos del backend (`src/`) y el modelo de `modelos/modelo_v1_1.joblib`.

## Pantallas

| Archivo | Pantalla | Requisitos |
|---|---|---|
| `paginas/registrar.py` | **Registrar brote** y **Resultado**: formulario validado, probabilidad calibrada con la capacidad real de la región y con un nivel de referencia, nivel de prioridad y factores SHAP | RF01, RF02, RF03, RF05, RNF01, RNF02 |
| `paginas/panel.py` | **Panel histórico**: brotes y diagnóstico específico por año, región, mes y alimento | RF07 |
| `paginas/monitoreo.py` | **Resultado real y monitoreo**: registro del diagnóstico obtenido, desempeño por año con alertas, desempeño en los brotes registrados y descarga del registro | RF08, RF09, RNF05, RNF06 |
| `paginas/acerca.py` | **Acerca del sistema**: arquitectura, cálculo de la probabilidad y uso responsable | RNF02 |

Archivos de apoyo: `app.py` (punto de entrada y menú), `comun.py` (carga del modelo, del explicador SHAP y de la base de datos, con caché) y `requirements.txt` (dependencias de la aplicación).

## Ejecutar en un computador

Desde la raíz del repositorio, con el entorno activado:

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

Sin configuración, el registro usa un archivo **SQLite** local (`datos_app/registro.db`).

## Base de datos PostgreSQL (opcional en local, usada en la nube)

La dirección de conexión se lee del secreto `REGISTRO_DB_URL`. Para usarla en un computador, crear el archivo `.streamlit/secrets.toml` (no se sube a GitHub):

```toml
REGISTRO_DB_URL = "postgresql://usuario:contraseña@servidor/base?sslmode=require"
```

La tabla `predicciones` se crea sola al iniciar.

## Publicar en Streamlit Community Cloud

1. En https://share.streamlit.io: **Create app** → repositorio `FranciscoLopez27/acif104_s9_equipo5`, rama `main`, archivo `app/app.py`.
2. **Advanced settings:** Python **3.13** y, en **Secrets**, la línea `REGISTRO_DB_URL = "..."` con la dirección de la base PostgreSQL (por ejemplo, de Neon).
3. **Deploy.** Cada cambio en la rama `main` actualiza la aplicación.

La versión de Python solo se elige al crear la aplicación. Streamlit Cloud instala las dependencias de `app/requirements.txt`.
