"""Entrena el modelo de producción y guarda el artefacto que usa la aplicación.

Reproduce la parte B del notebook 04 en un solo comando, para el reentrenamiento anual (RNF06):
  1. Validación cruzada temporal de ventana creciente: cada año desde --desde-vc se predice con un
     modelo entrenado solo con los años anteriores (predicciones fuera de muestra).
  2. Calibración de Platt y umbral con margen, calculados con esas predicciones: el umbral apunta a una
     exhaustividad de 0,75 para que la meta de 0,70 (RNF05) se cumpla también en los años difíciles.
  3. Random Forest con ponderación de clases entrenado con todos los años disponibles.
  4. Artefacto con modelo, codificador, calibrador, umbral, niveles, tasas regionales y catálogos.
  5. Tablas 05_* de results/tablas: desempeño por meta de umbral, por año, por región y por nivel. La página
     de monitoreo de la aplicación las lee, así que se actualizan junto con el modelo.

Uso, desde la raíz del repositorio:
    python scripts/entrenar_modelo.py                      # usa todos los años de data/
    python scripts/entrenar_modelo.py --version 1.2 --salida modelos/modelo_v1_2.joblib
    python scripts/entrenar_modelo.py --meta-umbral 0.80    # más margen: detecta más y marca más brotes
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
# noqa: E402
from src import datos as D, evaluacion as E, produccion as PR       
# noqa: E402
from src.calibracion import Calibrador, error_calibracion           
from src.config import META_RECALL, META_UMBRAL, guardar_tabla
# metas que se comparan en la tabla 05_umbral_margen.csv
METAS = [0.70, 0.725, 0.75, 0.775, 0.80]
# límite entre los niveles bajo y medio
CORTE_MEDIO = 0.10        


def resumen_meta(meta, y, pc, region_o_anio):
    """Efecto de calcular el umbral para una exhaustividad objetivo: años que cumplen la meta de RNF05."""
    u = E.umbral_para_recall(y, pc, meta)
    m = E.metricas(y, pc, u)
    anual = [E.metricas(y[region_o_anio == a], pc[region_o_anio == a], u)["Recall"] for a in np.unique(region_o_anio)]
    return {"Meta del umbral": meta, "Umbral": u, "Recall": m["Recall"], "Precisión": m["Precisión"],
            "% marcados": 100 * (pc >= u).mean(), "Años que cumplen": sum(r >= META_RECALL for r in anual),
            "Años": len(anual), "Recall mínimo anual": min(anual)}


def umbral_prospectivo(y, p, anio, meta, primero):
    """Prueba más exigente: el umbral y la calibración de cada año se calculan SOLO con los años anteriores,
    como ocurriría en el uso real."""
    filas = []
    for a in [a for a in np.unique(anio) if a >= primero]:
        previo, actual = anio < a, anio == a
        cal = Calibrador("platt").fit(p[previo], y[previo])
        u = E.umbral_para_recall(y[previo], cal.transform(p[previo]), meta)
        m = E.metricas(y[actual], cal.transform(p[actual]), u)
        filas.append({"Meta del umbral": meta, "Año": a, "Umbral": u, "Recall": m["Recall"], "Precisión": m["Precisión"]})
    return filas


def main():
    parser = argparse.ArgumentParser(description="Entrena el modelo de producción de Priorización ETA.")
    parser.add_argument("--version", default="1.1", help="versión del modelo que se guarda en el artefacto")
    parser.add_argument("--desde-vc", type=int, default=2019, help="primer año de la validación cruzada temporal")
    parser.add_argument("--meta-umbral", type=float, default=META_UMBRAL,
                        help="exhaustividad objetivo con que se calcula el umbral (RNF05 exige 0,70)")
    parser.add_argument("--salida", type=Path, default=PR.RUTA_MODELO, help="ruta del artefacto (.joblib)")
    args = parser.parse_args()

    t0 = time.time()
    # confirmados con diagnóstico, 2012 en adelante  
    datos = D.preparar(D.cargar())                                   
    ultimo = int(datos["Año estadistico"].max())
    print(f"Datos: {len(datos)} brotes, {int(datos['Año estadistico'].min())}–{ultimo}")

    # 1. Predicciones fuera de muestra
    p, y, anio = PR.predicciones_fuera_de_muestra(datos, range(args.desde_vc, ultimo + 1))

    # 2. Calibración y umbral
    calibrador = Calibrador("platt").fit(p, y)
    pc = calibrador.transform(p)
    umbral = E.umbral_para_recall(y, pc, args.meta_umbral)
    m = E.metricas(y, pc, umbral)
    print(f"Validación cruzada temporal {args.desde_vc}–{ultimo}: AUC-PR {m['AUC-PR']:.3f} | "
          f"Brier {m['Brier']:.3f} | ECE {error_calibracion(y, pc):.3f} | umbral {umbral:.3f} (objetivo {args.meta_umbral:.2f})")
    por_anio = []
    for a in range(args.desde_vc, ultimo + 1):
        i = anio == a
        ma = E.metricas(y[i], pc[i], umbral)
        estado = "cumple" if ma["Recall"] >= META_RECALL else "BAJO LA META"
        print(f"  {a}: AUC-PR {ma['AUC-PR']:.3f} | exhaustividad {ma['Recall']:.3f} ({estado})")
        por_anio.append({"Año": a, "Brotes": int(i.sum()), "AUC-PR": ma["AUC-PR"], "Recall": ma["Recall"],
                         "Precisión": ma["Precisión"]})

    # Regiones: mismas predicciones fuera de muestra, reunidas por región
    region = datos[datos["Año estadistico"] >= args.desde_vc].sort_values("Año estadistico", kind="stable")["Región de consumo"].values
    base = E.umbral_para_recall(y, pc, META_RECALL)
    por_region = []
    for r in np.unique(region):
        i = region == r
        pos = i & (y == 1)
        por_region.append({"Región": r, "Brotes": int(i.sum()), "Específicos": int(pos.sum()),
                           "Recall sin margen": (pc[pos] >= base).mean(), "Recall": (pc[pos] >= umbral).mean(),
                           "Precisión": y[i & (pc >= umbral)].mean() if (i & (pc >= umbral)).any() else np.nan,
                           "% marcados": 100 * (pc[i] >= umbral).mean()})
    por_region = pd.DataFrame(por_region).sort_values("Brotes", ascending=False)
    alto = round(umbral, 3)
    niveles = pd.DataFrame([{"Nivel": n, "Brotes (%)": 100 * k.mean(), "% con diagnóstico específico": 100 * y[k].mean()}
                            for n, k in (("Alto", pc >= alto), ("Medio", (pc >= CORTE_MEDIO) & (pc < alto)),
                                         ("Bajo", pc < CORTE_MEDIO))])
    metas = pd.DataFrame([resumen_meta(t, y, pc, anio) for t in METAS])
    prosp = pd.DataFrame(sum([umbral_prospectivo(y, p, anio, t, args.desde_vc + 2) for t in (META_RECALL, args.meta_umbral)], []))
    print("\nEfecto de la meta del umbral:\n" + metas.round(3).to_string(index=False))
    print("\nUmbral calculado solo con años anteriores:\n" + prosp.round(3).to_string(index=False))
    print("\nPor región:\n" + por_region.round(3).to_string(index=False))
    print("\nNiveles:\n" + niveles.round(1).to_string(index=False) + "\n")
    for t, nombre in ((pd.DataFrame(por_anio), "05_vc_por_anio_margen"), (por_region.reset_index(drop=True), "05_vc_por_region_margen"),
                      (niveles, "05_niveles_prioridad_margen"), (metas, "05_umbral_margen"), (prosp, "05_umbral_prospectivo")):
        guardar_tabla(t, nombre)

    # 3. Modelo con todos los años
    part = D.particionar(datos, fin_entrenamiento=ultimo, fin_validacion=ultimo)
    modelo, codificador = PR.entrenar_rf(part)

    # 4. Artefacto
    datos_hist = D.preparar(D.cargar(), desde=2011)                  
    artefacto = {
        "version": args.version,
        "fecha_entrenamiento": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "anios_entrenamiento": f"{int(part['tr']['Año estadistico'].min())}–{ultimo}",
        "modelo": modelo, "codificador": codificador, "calibrador": calibrador,
        "umbral": umbral, "niveles": {"alto": alto, "medio": CORTE_MEDIO},
        "meta_umbral": args.meta_umbral, "umbral_sin_margen": base,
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
