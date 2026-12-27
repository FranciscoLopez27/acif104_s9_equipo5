"""Reproduce la evaluación en el conjunto de prueba (2023–2025) en un solo comando.

  1. Umbral de cada candidato con validación cruzada temporal 2019–2022 (exhaustividad ≥ 0,70).
  2. Reentrena cada candidato con 2012–2022 y lo evalúa en prueba (tabla 03_prueba_final.csv).
  3. Desempeño del Random Forest por año y por región, y efecto de la calibración de Platt.
  4. Repite los puntos 1 a 3 del Random Forest con el umbral con margen (exhaustividad objetivo de 0,75).
  5. Compara lo obtenido con las tablas publicadas en results/tablas y avisa si algo no coincide.

Uso, desde la raíz del repositorio:
    python scripts/evaluar_prueba.py              # técnicas de ML, cerca de 1 minuto, sin GPU
    python scripts/evaluar_prueba.py --con-redes  # agrega el MLP refinado y el Transformer ajustado; requiere
                                                  # PyTorch y cerca de 40 minutos en CPU
Termina con código 0 si todo coincide y 1 si hay diferencias.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
# noqa: E402
from src import balanceo as B, datos as D, evaluacion as E, modelos_ml as ML
from src.calibracion import Calibrador, error_calibracion
from src.config import CAT, DIR_TAB, META_RECALL, META_UMBRAL, NUM, guardar_tabla

ANIOS_VC = [2019, 2020, 2021, 2022]
# hiperparámetros elegidos en el notebook 02 y balanceo elegido en el notebook 03
CANDIDATOS = {
    "Random Forest": ({"max_depth": None, "min_samples_leaf": 5}, "Ponderación de clases"),
    "Gradient boosting": ({"learning_rate": 0.03, "max_depth": 6, "l2_regularization": 1.0}, "Sin balanceo"),
    "Regresión logística": ({"C": 0.01}, "Ponderación de clases"),
}
SEMILLAS_REDES = [42, 7, 123, 2024, 99]


def predecir_ml(nombre, tr, destino):
    """Entrena un candidato con tr y devuelve sus probabilidades para destino."""
    params, balanceo = CANDIDATOS[nombre]
    cod = D.Codificador().fit(tr[CAT + NUM])
    M, y, w = B.balancear(cod.transform(tr[CAT + NUM]), tr.y.values, balanceo, cod)
    modelo = ML.ajustar(ML.crear_modelo(nombre, params, cod), M, y, w)
    return ML.probabilidad(modelo, cod.transform(destino[CAT + NUM]))


def config_redes():
    """Arquitectura, opciones y épocas de las dos redes finalistas, leídas de las tablas de los notebooks 03 y 05."""
    from src import busqueda as BU
    mlp = pd.read_csv(DIR_TAB / "03_busqueda_mlp.csv").iloc[0]
    ep_mlp = pd.read_csv(DIR_TAB / "03_mlp_original_vs_refinado.csv", index_col=0).loc["MLP refinado", "Épocas media"]
    capas = tuple(int(c) for c in mlp["Capas"].strip("()").split(",") if c.strip())
    tra = "Transformer tabular"
    arq, lr = BU.arquitectura(pd.read_csv(DIR_TAB / "05_busqueda_transformer.csv").iloc[0], tra)
    ep_tra = pd.read_csv(DIR_TAB / "05_redes_cinco_semillas.csv").set_index("Modelo").loc["Transformer tabular ajustado", "Épocas"]
    return {"MLP refinado": ("MLP", {"capas": capas, "dropout": float(mlp["Dropout"])}, float(mlp["Tasa aprendizaje"]),
                             float(mlp["Weight decay"]), int(round(ep_mlp))),
            "Transformer tabular ajustado": (tra, arq, lr, BU.WEIGHT_DECAY, int(round(ep_tra)))}


def predecir_red(config, tr, destino):
    """Red con un número fijo de épocas: promedio de cinco semillas."""
    from src import redes as R
    red, arq, lr, wd, epocas = config
    cod = D.Codificador().fit(tr[CAT + NUM])
    M = cod.transform(tr[CAT + NUM])
    prep = R.PreparadorRed(cod).fit(M)
    entrada = prep.tensores(cod.transform(destino[CAT + NUM]))
    return np.mean([R.predecir(R.entrenar_red(red, prep, M, tr.y.values, arq=arq, epocas=epocas, lr=lr,
                                              weight_decay=wd, semilla=s)[0], *entrada) for s in SEMILLAS_REDES], axis=0)


def por_grupo(te, p, umbral, columna):
    """Exhaustividad, precisión y porcentaje de brotes marcados en cada valor de una columna."""
    filas = []
    for valor, g in te.assign(p=p).groupby(columna):
        marcados = g.p >= umbral
        filas.append({columna: valor, "Brotes": len(g), "Específicos": int(g.y.sum()),
                      "AUC-PR": E.average_precision_score(g.y, g.p) if g.y.nunique() > 1 else np.nan,
                      "Recall": (marcados & (g.y == 1)).sum() / g.y.sum() if g.y.sum() else np.nan,
                      "Precisión": (marcados & (g.y == 1)).sum() / marcados.sum() if marcados.sum() else np.nan,
                      "% marcados": 100 * marcados.mean()})
    return pd.DataFrame(filas)


def comparar(nuevo, archivo, indice, columnas, tolerancia):
    """Compara con la tabla publicada. Devuelve True si todas las diferencias están bajo la tolerancia."""
    publicado = pd.read_csv(DIR_TAB / f"{archivo}.csv")
    a, b = nuevo.set_index(indice)[columnas], publicado.set_index(indice)[columnas]
    dif = float((a - b.loc[a.index]).abs().max().max())
    print(f"  {archivo}.csv: diferencia máxima {dif:.1e} → {'coincide' if dif <= tolerancia else 'NO COINCIDE'}")
    return dif <= tolerancia


def main():
    parser = argparse.ArgumentParser(description="Reproduce la evaluación en prueba 2023–2025.")
    parser.add_argument("--con-redes", action="store_true", help="incluye las dos redes finalistas (requiere PyTorch)")
    parser.add_argument("--tolerancia", type=float, default=1e-6, help="diferencia aceptada en las técnicas de ML")
    args = parser.parse_args()

    datos = D.preparar(D.cargar())
    particiones = [D.particionar(datos, fin_entrenamiento=k - 1, fin_validacion=k) for k in ANIOS_VC]
    final = D.particionar(datos, fin_entrenamiento=2022, fin_validacion=2022)
    te, y_te = final["te"], final["te"].y.values
    y_vc = np.concatenate([p["va"].y.values for p in particiones])
    print(f"Prueba 2023–2025: {len(te)} brotes, {y_te.sum()} con diagnóstico específico "
          f"(línea base del AUC-PR: {y_te.mean():.3f})\n")

    modelos = {n: (lambda tr, d, n=n: predecir_ml(n, tr, d)) for n in CANDIDATOS}
    if args.con_redes:
        for nombre, config in config_redes().items():
            modelos[nombre] = lambda tr, d, c=config: predecir_red(c, tr, d)

    filas, vc, prueba = [], {}, {}
    for nombre, f in modelos.items():
        vc[nombre] = np.concatenate([f(p["tr"], p["va"]) for p in particiones])
        prueba[nombre] = f(final["tr"], te)
        _, lo, hi = E.bootstrap_ic(y_te, prueba[nombre])
        filas.append({"Candidato": nombre, "IC inf": lo, "IC sup": hi,
                      **E.metricas(y_te, prueba[nombre], E.umbral_para_recall(y_vc, vc[nombre], META_RECALL))})
    tabla = pd.DataFrame(filas).sort_values("AUC-PR", ascending=False).reset_index(drop=True)
    print(tabla[["Candidato", "AUC-PR", "IC inf", "IC sup", "AUC-ROC", "Umbral", "Recall", "Precisión", "F1",
                 "Brier"]].round(3).to_string(index=False), "\n")

    if args.con_redes:
        guardar_tabla(tabla, "05_prueba_con_redes")
        rf = prueba["Random Forest"]
        dif = [{"Comparación": f"Random Forest − {n}", **dict(zip(["Diferencia AUC-PR", "IC inf", "IC sup"],
                E.bootstrap_diferencia(y_te, rf, prueba[n])))} for n in prueba if n != "Random Forest"]
        guardar_tabla(pd.DataFrame(dif), "05_prueba_diferencias_con_redes")
        print(pd.DataFrame(dif).round(3).to_string(index=False), "\n")

    # Random Forest con el umbral original (0,70) y con margen (0,75)
    p_vc, p_te = vc["Random Forest"], prueba["Random Forest"]
    cal = Calibrador("platt").fit(p_vc, y_vc)
    resumen, anual, regional = [], [], []
    for meta in (META_RECALL, META_UMBRAL):
        u = E.umbral_para_recall(y_vc, p_vc, meta)
        m = E.metricas(y_te, p_te, u)
        resumen.append({"Meta del umbral": meta, "Umbral": u, "Umbral calibrado": float(cal.transform([u])[0]),
                        "Recall": m["Recall"], "Precisión": m["Precisión"], "F1": m["F1"],
                        "% marcados": 100 * (p_te >= u).mean()})
        anual.append(por_grupo(te, p_te, u, "Año estadistico").assign(**{"Meta del umbral": meta}))
        # por región, el umbral redondeado a 3 decimales, igual que en el notebook 03
        regional.append(por_grupo(te, p_te, round(u, 3), "Región de consumo").assign(**{"Meta del umbral": meta}))
    resumen = pd.DataFrame(resumen)
    print("Random Forest en prueba según la meta del umbral:\n" + resumen.round(3).to_string(index=False))
    for t, col in ((anual, "Año estadistico"), (regional, "Región de consumo")):
        ancha = pd.concat(t).pivot(index=col, columns="Meta del umbral", values="Recall")
        print(f"\nExhaustividad por {col.lower()} (cumplen: {(ancha >= META_RECALL).sum().to_dict()})\n"
              + ancha.round(3).to_string())
    guardar_tabla(resumen, "05_prueba_umbral_margen")
    guardar_tabla(pd.concat(anual, ignore_index=True), "05_prueba_por_anio_margen")
    guardar_tabla(pd.concat(regional, ignore_index=True), "05_prueba_por_region_margen")
    pc = cal.transform(p_te)
    print(f"\nCalibración de Platt en prueba: Brier {E.brier_score_loss(y_te, p_te):.3f} → "
          f"{E.brier_score_loss(y_te, pc):.3f} | ECE {error_calibracion(y_te, p_te):.3f} → "
          f"{error_calibracion(y_te, pc):.3f}")

    print("\nComparación con las tablas publicadas:")
    cols = ["AUC-PR", "IC inf", "IC sup", "AUC-ROC", "Brier", "Umbral", "Recall", "Precisión", "F1"]
    bien = comparar(tabla[tabla.Candidato.isin(CANDIDATOS)], "03_prueba_final", "Candidato", cols, args.tolerancia)
    bien &= comparar(anual[0].rename(columns={"Año estadistico": "Año"}), "03_prueba_por_anio", "Año",
                     ["AUC-PR", "Recall", "Precisión"], args.tolerancia)
    bien &= comparar(regional[0], "03_prueba_por_region", "Región de consumo", ["AUC-PR", "Recall", "% marcados"],
                     args.tolerancia)
    if args.con_redes:
        # las redes pueden variar levemente entre equipos
        bien &= comparar(tabla[tabla.Candidato == "MLP refinado"], "03_prueba_final", "Candidato", ["AUC-PR", "Brier"], 0.02)
    print("Resultado:", "la evaluación se reproduce" if bien else "HAY DIFERENCIAS con lo publicado")
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
