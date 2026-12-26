"""Prueba de carga del backend con usuarios concurrentes (RNF03, escalabilidad).

Cada usuario es un hilo, igual que cada sesión en el servidor de Streamlit. Todos comparten el modelo y el
explicador SHAP. Hay dos escenarios:
  - Ráfaga (por defecto): todos parten al mismo tiempo y envían brotes seguidos, sin pausas. Es el peor caso.
  - Uso normal (--pausa 60): entre un brote y otro cada usuario tarda en completar el formulario, un tiempo al
    azar entre la mitad y una vez y media de la pausa.
Cada solicitud recorre el flujo completo: preparar el brote → dos escenarios → explicación SHAP → guardar en la base de registro.
Se mide la latencia, los errores y que no se repita ningún identificador.

Usa una base SQLite temporal: no toca la base de la aplicación publicada.

Uso, desde la raíz del repositorio:
    python scripts/prueba_carga.py
    python scripts/prueba_carga.py --usuarios 10 25 50 --solicitudes 3 --pausa 60 --tabla 05_prueba_carga_uso_normal
"""
import argparse
import os
import platform
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
# noqa: E402
from src import datos as D, produccion as PR, registro as REG
from src.config import CAT, NUM, guardar_tabla

# latencia máxima exigida por RNF03
META_MS = 2000


def crear_explicador(art, datos):
    """El mismo explicador SHAP de la aplicación (app/comun.py): 100 brotes reales de fondo."""
    import shap
    tr = D.particionar(datos, fin_entrenamiento=2025, fin_validacion=2025)["tr"]
    fondo = art["codificador"].transform(tr.sample(100, random_state=42)[CAT + NUM])
    return shap.TreeExplainer(art["modelo"], data=fondo, feature_perturbation="interventional")


def brotes_de_prueba(datos, n, semilla=42):
    """Entradas de formulario tomadas de brotes reales, con fecha de notificación en 2026."""
    entradas = []
    for _, f in datos.sample(n, random_state=semilla).iterrows():
        notif = pd.Timestamp("2026-01-05") + pd.Timedelta(days=int(f["mes"]) * 25)
        retraso = f["retraso_notif"]
        entradas.append({"fecha_notificacion": notif,
                         "fecha_ingestion": None if pd.isna(retraso) else notif - pd.Timedelta(days=int(retraso)),
                         "incubacion": None if pd.isna(f["incubacion"]) else int(f["incubacion"]),
                         "region": f["Región de consumo"], "comuna": f["comuna de consumo"],
                         "local_elaboracion": f["Local de elaboración"], "local_consumo": f["Local consumo"],
                         "grandes_grupos": f["Grandes grupos alimentos sospechoso"], "grupo": f["Grupo Alimento Sospechoso"],
                         "subagrupacion": f["Sub agrupación alimento sospechoso"], "alimento": f["Alimento Sospechoso"]})
    return entradas


def simular(usuarios, solicitudes, art, explicador, entradas, motor, pausa=0):
    """Lanza `usuarios` hilos a la vez. Devuelve latencias (ms), identificadores, errores y duración (s)."""
    salida = threading.Barrier(usuarios)
    latencias, ids, errores = [], [], []

    def usuario(u):
        azar = np.random.default_rng(u)
        salida.wait()
        for k in range(solicitudes):
            if pausa:
                # la primera espera parte de 0 para que los usuarios no lleguen todos juntos
                time.sleep(pausa * azar.uniform(0.0 if k == 0 else 0.5, 1.5))
            entrada = entradas[(u * solicitudes + k) % len(entradas)]
            t0 = time.perf_counter()
            try:
                fila = PR.preparar_brote(entrada, art)
                resultado = PR.predecir(fila, art)
                PR.explicar(fila, art, explicador)
                ids.append(REG.guardar_prediccion(motor, entrada, resultado, art["version"]))
                latencias.append(1000 * (time.perf_counter() - t0))
            except Exception as e:
                errores.append(type(e).__name__)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(usuarios) as ejecutor:
        list(ejecutor.map(usuario, range(usuarios)))
    return np.array(latencias), ids, errores, time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser(description="Prueba de carga con usuarios concurrentes.")
    parser.add_argument("--usuarios", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    parser.add_argument("--solicitudes", type=int, default=5, help="brotes que envía cada usuario")
    parser.add_argument("--pausa", type=float, default=0, help="segundos promedio entre brotes de un mismo usuario")
    parser.add_argument("--tabla", default="05_prueba_carga", help="nombre de la tabla en results/tablas")
    args = parser.parse_args()

    datos = D.preparar(D.cargar())
    art = PR.cargar_artefacto()
    explicador = crear_explicador(art, datos)
    entradas = brotes_de_prueba(datos, 200)
    print(f"Equipo: {os.cpu_count()} núcleos, {platform.system()}, Python {platform.python_version()} | "
          f"modelo v{art['version']}\n")

    filas = []
    with tempfile.TemporaryDirectory() as carpeta:
        motor = REG.crear_motor(f"sqlite:///{Path(carpeta) / 'carga.db'}")
        # calentamiento: la primera solicitud incluye cargas que no se repiten
        simular(1, 3, art, explicador, entradas, motor)
        for n in args.usuarios:
            ms, ids, errores, seg = simular(n, args.solicitudes, art, explicador, entradas, motor, args.pausa)
            total = n * args.solicitudes
            p50, p95 = np.percentile(ms, [50, 95]) if len(ms) else (np.nan, np.nan)
            filas.append({"Usuarios": n, "Solicitudes": total, "Errores": len(errores),
                          "IDs repetidos": len(ids) - len(set(ids)), "Mediana (ms)": p50, "P95 (ms)": p95,
                          "Máximo (ms)": ms.max() if len(ms) else np.nan, "Solicitudes por segundo": len(ms) / seg,
                          "Cumple RNF03": "Sí" if not errores and p95 < META_MS else "No"})
            print(f"{n:3d} usuarios: mediana {p50:6.0f} ms | P95 {p95:6.0f} ms | {len(ms) / seg:5.1f} solicitudes/s | "
                  f"errores {len(errores)}{' ' + str(set(errores)) if errores else ''}")
        guardados = len(REG.tabla(motor))
        motor.dispose()
    tabla = pd.DataFrame(filas)
    guardar_tabla(tabla, args.tabla)
    esperados = 3 + int((tabla["Solicitudes"] - tabla["Errores"]).sum())
    print(f"\nRegistros en la base: {guardados} de {esperados} esperados")


if __name__ == "__main__":
    main()
