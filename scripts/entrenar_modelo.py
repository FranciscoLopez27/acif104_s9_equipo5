"""Entrena el modelo de producción y guarda el artefacto que usa la aplicación.

Reproduce la parte B del notebook 04 en un solo comando, para el reentrenamiento anual (RNF06):
  1. Validación cruzada temporal de ventana creciente: cada año desde --desde-vc se predice con un
     modelo entrenado solo con los años anteriores (predicciones fuera de muestra).
  2. Calibración de Platt y umbral para una exhaustividad ≥ 0,70, calculados con esas predicciones.
  3. Random Forest con ponderación de clases entrenado con todos los años disponibles.
  4. Artefacto con modelo, codificador, calibrador, umbral, niveles, tasas regionales y catálogos.

Uso, desde la raíz del repositorio:
    python scripts/entrenar_modelo.py                      # usa todos los años de data/
    python scripts/entrenar_modelo.py --version 1.1 --salida modelos/modelo_v1_1.joblib
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src import datos as D, evaluacion as E, produccion as PR       # noqa: E402
from src.calibracion import Calibrador, error_calibracion           # noqa: E402

META_RECALL = 0.70        # exhaustividad mínima (RNF05)
CORTE_MEDIO = 0.10        # límite entre los niveles bajo y medio


def main():
    parser = argparse.ArgumentParser(description="Entrena el modelo de producción de Priorización ETA.")
    parser.add_argument("--version", default="1.0", help="versión del modelo que se guarda en el artefacto")
    parser.add_argument("--desde-vc", type=int, default=2019, help="primer año de la validación cruzada temporal")
    parser.add_argument("--salida", type=Path, default=PR.RUTA_MODELO, help="ruta del artefacto (.joblib)")
    args = parser.parse_args()

    t0 = time.time()
    datos = D.preparar(D.cargar())                                   # confirmados con diagnóstico, 2012 en adelante
    ultimo = int(datos["Año estadistico"].max())
    print(f"Datos: {len(datos)} brotes, {int(datos['Año estadistico'].min())}–{ultimo}")

    # 1. Predicciones fuera de muestra
    p, y, anio = PR.predicciones_fuera_de_muestra(datos, range(args.desde_vc, ultimo + 1))

    # 2. Calibración y umbral
    calibrador = Calibrador("platt").fit(p, y)
    pc = calibrador.transform(p)
    umbral = E.umbral_para_recall(y, pc, META_RECALL)
    m = E.metricas(y, pc, umbral)
    print(f"Validación cruzada temporal {args.desde_vc}–{ultimo}: AUC-PR {m['AUC-PR']:.3f} | "
          f"Brier {m['Brier']:.3f} | ECE {error_calibracion(y, pc):.3f} | umbral {umbral:.3f}")
    for a in range(args.desde_vc, ultimo + 1):
        i = anio == a
        ma = E.metricas(y[i], pc[i], umbral)
        estado = "cumple" if ma["Recall"] >= META_RECALL else "BAJO LA META"
        print(f"  {a}: AUC-PR {ma['AUC-PR']:.3f} | exhaustividad {ma['Recall']:.3f} ({estado})")

    # 3. Modelo con todos los años
    part = D.particionar(datos, fin_entrenamiento=ultimo, fin_validacion=ultimo)
    modelo, codificador = PR.entrenar_rf(part)

    # 4. Artefacto
    datos_hist = D.preparar(D.cargar(), desde=2011)                  # 2011 solo como historia de las tasas
    artefacto = {
        "version": args.version,
        "fecha_entrenamiento": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "anios_entrenamiento": f"{int(part['tr']['Año estadistico'].min())}–{ultimo}",
        "modelo": modelo, "codificador": codificador, "calibrador": calibrador,
        "umbral": umbral, "niveles": {"alto": round(umbral, 3), "medio": CORTE_MEDIO},
        "referencia_tasa": float(np.percentile(part["tr"]["tasa_hist_region"], 75)),
        "tasas": PR.tasa_para_anio(datos_hist, ultimo + 1),
        "catalogos": PR.catalogos(datos),
        "metricas_vc": {"auc_pr": float(m["AUC-PR"]), "brier": float(m["Brier"])},
    }
    ruta = PR.guardar_artefacto(artefacto, args.salida)
    print(f"Artefacto v{args.version} guardado en {ruta} ({ruta.stat().st_size / 1e6:.1f} MB) "
          f"en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
