"""Registro de predicciones y resultados reales (RF08, RNF06).

Cada predicción se guarda con su fecha, la versión del modelo y los datos ingresados. Al cerrar la
investigación se registra el resultado real, y con esos pares (predicción, resultado) se mide el desempeño
del modelo en brotes nuevos.

La base de datos se elige con una dirección de conexión (URL de SQLAlchemy):
- En la nube: PostgreSQL externo (por ejemplo, Neon), para que los registros no se pierdan al reiniciar.
- En un computador sin configuración: un archivo SQLite local (datos_app/registro.db).
El código SQL es estándar, así que funciona igual con ambas."""
import json
import threading
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError

from .config import RAIZ

# Varios usuarios pueden registrar al mismo tiempo: dentro del servidor se numera de a uno, y si otra copia de
# la aplicación tomó el mismo número, la clave primaria lo rechaza y se reintenta con el siguiente.
_TURNO = threading.Lock()
MAX_INTENTOS = 10

RUTA_SQLITE = RAIZ / "datos_app" / "registro.db"

ESQUEMA = """
CREATE TABLE IF NOT EXISTS predicciones (
    id                 TEXT PRIMARY KEY,
    fecha_registro     TEXT NOT NULL,
    version_modelo     TEXT NOT NULL,
    region             TEXT NOT NULL,
    comuna             TEXT NOT NULL,
    alimento           TEXT NOT NULL,
    fecha_notificacion TEXT NOT NULL,
    entrada            TEXT NOT NULL,
    prob_real          REAL NOT NULL,
    prob_referencia    REAL NOT NULL,
    nivel              TEXT NOT NULL,
    conclusion         TEXT,
    diagnostico        TEXT,
    agente             TEXT,
    fecha_cierre       TEXT
)
"""


def crear_motor(url=None):
    """Crea la conexión a la base y la tabla si no existe. Sin URL usa SQLite local."""
    if not url:
        RUTA_SQLITE.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{RUTA_SQLITE}"
    # pool_pre_ping: reconecta si la base se suspendió
    motor = create_engine(url, pool_pre_ping=True)   
    with motor.begin() as con:
        con.execute(text(ESQUEMA))
    return motor


def tipo_base(motor):
    """'PostgreSQL' o 'SQLite', para informarlo en la aplicación."""
    return "PostgreSQL" if motor.dialect.name == "postgresql" else "SQLite"


def nuevo_id(con, anio):
    """Identificador correlativo por año: ETA-2026-0001, ETA-2026-0002, …"""
    n = con.execute(text("SELECT COUNT(*) FROM predicciones WHERE id LIKE :patron"),
                    {"patron": f"ETA-{anio}-%"}).scalar()
    return f"ETA-{anio}-{n + 1:04d}"


def guardar_prediccion(motor, entrada, resultado, version):
    """Guarda una predicción y devuelve su identificador, sin repetirlo aunque haya registros simultáneos."""
    with _TURNO:
        for intento in range(MAX_INTENTOS):
            try:
                return _insertar(motor, entrada, resultado, version)
            except IntegrityError:
                if intento == MAX_INTENTOS - 1:
                    raise


def _insertar(motor, entrada, resultado, version):
    f_not = pd.Timestamp(entrada["fecha_notificacion"])
    datos = {k: (str(v) if v is not None else None) for k, v in entrada.items()}
    # begin(): confirma al salir, o deshace si hay error
    with motor.begin() as con:                         
        ident = nuevo_id(con, f_not.year)
        con.execute(text(
            "INSERT INTO predicciones (id, fecha_registro, version_modelo, region, comuna, alimento, "
            "fecha_notificacion, entrada, prob_real, prob_referencia, nivel) VALUES (:id, :fecha_registro, "
            ":version, :region, :comuna, :alimento, :fecha_notificacion, :entrada, :prob_real, "
            ":prob_referencia, :nivel)"),
            {"id": ident, "fecha_registro": datetime.now().isoformat(timespec="seconds"), "version": version,
             "region": entrada["region"], "comuna": entrada["comuna"], "alimento": entrada["alimento"],
             "fecha_notificacion": f_not.date().isoformat(), "entrada": json.dumps(datos, ensure_ascii=False),
             "prob_real": float(resultado["prob_real"]), "prob_referencia": float(resultado["prob_referencia"]),
             "nivel": resultado["nivel_real"]})
    return ident


def registrar_resultado(motor, ident, conclusion, diagnostico, agente, fecha_cierre):
    """Completa el resultado real de una predicción ya registrada."""
    with motor.begin() as con:
        con.execute(text("UPDATE predicciones SET conclusion = :conclusion, diagnostico = :diagnostico, "
                         "agente = :agente, fecha_cierre = :fecha_cierre WHERE id = :id"),
                    {"conclusion": conclusion, "diagnostico": diagnostico, "agente": agente or None,
                     "fecha_cierre": str(fecha_cierre), "id": ident})


def tabla(motor):
    """Todas las predicciones registradas, de la más reciente a la más antigua."""
    with motor.connect() as con:
        return pd.read_sql(text("SELECT * FROM predicciones ORDER BY fecha_registro DESC"), con)


def metricas(registros, umbral):
    """Desempeño del modelo en los brotes registrados con resultado real y conclusión «se confirma».

    Se usan solo los confirmados, porque la probabilidad corresponde a un brote que se confirme como ETA."""
    cerrados = registros[(registros.conclusion == "Se confirma") & registros.diagnostico.notna()]
    if len(cerrados) == 0:
        return None
    y = (cerrados.diagnostico == "Específico").astype(int).values
    p = cerrados.prob_real.values
    marcados = p >= umbral
    return {"Brotes con resultado": len(cerrados),
            "% específico": 100 * y.mean(),
            "Exhaustividad": (marcados & (y == 1)).sum() / y.sum() if y.sum() else np.nan,
            "Precisión": (marcados & (y == 1)).sum() / marcados.sum() if marcados.sum() else np.nan,
            "AUC-PR": average_precision_score(y, p) if 0 < y.sum() < len(y) else np.nan,
            "Probabilidad media": 100 * p.mean()}
