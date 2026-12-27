"""Búsqueda de hiperparámetros de las redes con el mismo presupuesto que tuvo el MLP (notebook 05).

El MLP se ajustó en el notebook 03 con 32 configuraciones × 3 semillas. Aquí el MLP con embeddings y el
Transformer tabular reciben el mismo presupuesto (32 × 3 = 96 entrenamientos cada uno), los mismos datos y
el mismo criterio (AUC-PR medio en validación). Cada entrenamiento se guarda al terminar, así que si la
búsqueda se interrumpe, al ejecutarla otra vez continúa donde quedó."""
import itertools

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import DIR_TAB

SEMILLAS_BUSQUEDA = [42, 7, 123]                    # las mismas de la búsqueda del MLP
WEIGHT_DECAY = 1e-2                                 # el elegido para el MLP; casi no influyó en esa búsqueda

# 4 × 2 × 2 × 2 = 32 configuraciones por red
GRILLAS_REDES = {
    "MLP con embeddings": {"emb_max": [8, 16, 24, 32], "capas": [(128, 64), (128, 64, 32)],
                           "dropout": [0.3, 0.5], "lr": [1e-3, 3e-4]},
    "Transformer tabular": {"d": [16, 32, 48, 64], "capas": [2, 3],
                            "dropout": [0.2, 0.4], "lr": [1e-3, 3e-4]},
}


def configuraciones(red):
    """Lista de configuraciones de una red: [{'emb_max': 8, 'capas': (128, 64), 'dropout': 0.3, 'lr': 0.001}, …]"""
    grilla = GRILLAS_REDES[red]
    return [dict(zip(grilla, valores)) for valores in itertools.product(*grilla.values())]


def _entrenar(red, cfg, semilla, prep, M_tr, y_tr, M_va, y_va):
    import torch
    from . import evaluacion as E, redes as R
    torch.set_num_threads(1)                        # un hilo por proceso: resultado reproducible en CPU
    arq = {k: v for k, v in cfg.items() if k != "lr"}
    m, ep, _ = R.entrenar_red(red, prep, M_tr, y_tr, M_va, y_va, arq=arq, lr=cfg["lr"],
                              weight_decay=WEIGHT_DECAY, semilla=semilla)
    p = R.predecir(m, *prep.tensores(M_va))
    return {"Red": red, **{k: str(v) for k, v in cfg.items()}, "Semilla": semilla,
            "AUC-PR": E.average_precision_score(y_va, p), "Brier": E.brier_score_loss(y_va, p),
            "Época": ep, "Parámetros": R.contar_parametros(m)}


def buscar(red, prep, M_tr, y_tr, M_va, y_va, procesos=2):
    """Entrena las 32 configuraciones × 3 semillas y devuelve el detalle, un entrenamiento por fila."""
    ruta = DIR_TAB / f"05_busqueda_detalle_{'embeddings' if 'embeddings' in red else 'transformer'}.csv"
    claves = list(GRILLAS_REDES[red]) + ["Semilla"]
    hecho = pd.read_csv(ruta, dtype={c: str for c in claves}) if ruta.exists() else pd.DataFrame(columns=claves)
    listas = set(map(tuple, hecho[claves].astype(str).values))
    pendientes = [(cfg, s) for cfg in configuraciones(red) for s in SEMILLAS_BUSQUEDA
                  if tuple(str(v) for v in cfg.values()) + (str(s),) not in listas]
    tareas = (delayed(_entrenar)(red, cfg, s, prep, M_tr, y_tr, M_va, y_va) for cfg, s in pendientes)
    for fila in Parallel(n_jobs=procesos, return_as="generator_unordered")(tareas):
        pd.DataFrame([fila]).to_csv(ruta, mode="a", header=not ruta.exists(), index=False)
    detalle = pd.read_csv(ruta).sort_values(claves).reset_index(drop=True)
    detalle.to_csv(ruta, index=False)
    return detalle


def resumir(detalle, red):
    """Media y desviación entre semillas de cada configuración, de mejor a peor."""
    hiper = list(GRILLAS_REDES[red])
    r = detalle.groupby(hiper).agg(**{"AUC-PR media": ("AUC-PR", "mean"), "AUC-PR DE": ("AUC-PR", "std"),
                                      "Brier": ("Brier", "mean"), "Épocas media": ("Época", "mean"),
                                      "Parámetros": ("Parámetros", "first")}).reset_index()
    return r.sort_values(["AUC-PR media", "AUC-PR DE"], ascending=[False, True]).reset_index(drop=True)


def arquitectura(fila, red):
    """Convierte la fila ganadora de resumir() en (arq, lr) para redes.entrenar_red."""
    arq = {"dropout": float(fila["dropout"])}
    if red == "MLP con embeddings":
        capas = tuple(int(c) for c in str(fila["capas"]).strip("()").split(",") if c.strip())
        arq.update(emb_max=int(fila["emb_max"]), capas=capas)
    else:
        arq.update(d=int(fila["d"]), capas=int(fila["capas"]))
    return arq, float(fila["lr"])
