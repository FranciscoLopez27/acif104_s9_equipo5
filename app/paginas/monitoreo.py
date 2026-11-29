"""Pantalla «Resultado real y monitoreo» (RF08, RF09, RNF05, RNF06)."""
from datetime import date

import pandas as pd
import streamlit as st

from comun import RAIZ, cargar_modelo, conectar_registro, nombre_region, porcentaje
from src import registro as REG

art = cargar_modelo()
META = 0.70                                                  # exhaustividad mínima exigida por RNF05

st.title("Resultado de la investigación y monitoreo")
st.caption("Al cerrar la investigación se registra el diagnóstico obtenido. Con estos datos se mide el desempeño "
           "del modelo en brotes nuevos y se decide su reentrenamiento.")

motor = conectar_registro()
registros = REG.tabla(motor)
pendientes = registros[registros.diagnostico.isna()]

# ---------------------------------------------------------------- registrar el resultado real (RF08)
with st.container(border=True):
    st.subheader("Registrar el resultado real")
    if pendientes.empty:
        st.info("No hay predicciones pendientes. Registre un brote en la página «Registrar brote».")
    else:
        etiqueta = {r.id: f"{r.id} · {r.comuna} · {r.alimento[:40]} · {porcentaje(r.prob_real)} ({r.nivel.lower()})"
                    for r in pendientes.itertuples()}
        with st.form("resultado_real", clear_on_submit=True):
            ident = st.selectbox("Brote *", list(etiqueta), format_func=etiqueta.get)
            c1, c2 = st.columns(2)
            conclusion = c1.radio("Conclusión del brote *", ["Se confirma", "Se descarta"], horizontal=True)
            diagnostico = c2.radio("Tipo de diagnóstico *", ["Específico", "Inespecífico"], horizontal=True)
            agente = c1.text_input("Agente identificado", placeholder="Por ejemplo: Salmonella spp.")
            cierre = c2.date_input("Fecha de cierre *", value=date.today(), max_value=date.today(),
                                   format="DD/MM/YYYY")
            if st.form_submit_button("Guardar resultado", type="primary"):
                REG.registrar_resultado(motor, ident, conclusion, diagnostico, agente, cierre)
                st.success(f"Resultado de {ident} guardado.")
                st.rerun()

# ---------------------------------------------------------------- monitoreo con datos históricos (RNF05, RNF06)
with st.container(border=True):
    st.subheader("Desempeño del modelo por año")
    st.caption(f"Validación cruzada temporal 2019–2025: cada año se predice con un modelo entrenado solo con los "
               f"años anteriores, con la misma calibración y umbral del modelo v{art['version']}. "
               f"Meta de exhaustividad (RNF05): ≥ {META:.2f}.")
    por_anio = pd.read_csv(RAIZ / "results" / "tablas" / "04_vc_por_anio.csv", index_col=0)
    por_anio["Estado"] = ["Cumple" if r >= META else "Bajo la meta" for r in por_anio["Recall"]]
    st.dataframe(por_anio.rename(columns={"Recall": "Exhaustividad"})
                 .style.format({"AUC-PR": "{:.3f}", "Exhaustividad": "{:.3f}", "Precisión": "{:.3f}"})
                 .map(lambda v: "color: #b45309; font-weight: 600" if v == "Bajo la meta" else "", subset=["Estado"]),
                 hide_index=True, width="stretch")
    bajo = por_anio[por_anio["Estado"] == "Bajo la meta"]
    if not bajo.empty:
        ultimo = por_anio.iloc[-1]
        st.warning(f"⚠ Alerta: {len(bajo)} de {len(por_anio)} años quedan bajo la meta de exhaustividad "
                   f"({', '.join(str(a) for a in bajo['Año'])}). En {int(ultimo['Año'])} la exhaustividad fue "
                   f"{ultimo['Recall']:.2f}. Se recomienda revisar la deriva por región y reentrenar con cada "
                   "nueva base anual del DEIS.")

# ---------------------------------------------------------------- monitoreo con los brotes registrados en la app
with st.container(border=True):
    st.subheader("Desempeño en los brotes registrados en la aplicación")
    m = REG.metricas(registros, art["umbral"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicciones registradas", len(registros))
    c2.metric("Con resultado real", int(registros.diagnostico.notna().sum()))
    c3.metric("Pendientes", len(pendientes))
    if m is None:
        st.info("Aún no hay brotes confirmados con resultado real. Las métricas aparecerán al registrarlos.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Exhaustividad", "—" if pd.isna(m["Exhaustividad"]) else f"{m['Exhaustividad']:.2f}",
                  delta=None if pd.isna(m["Exhaustividad"]) else f"{m['Exhaustividad'] - META:+.2f} frente a la meta")
        c2.metric("Precisión", "—" if pd.isna(m["Precisión"]) else f"{m['Precisión']:.2f}")
        c3.metric("AUC-PR", "—" if pd.isna(m["AUC-PR"]) else f"{m['AUC-PR']:.2f}")
        c4.metric("Prob. media / % real", f"{m['Probabilidad media']:.0f}% / {m['% específico']:.0f}%")
        st.caption(f"Calculado con {m['Brotes con resultado']} brotes confirmados. Con pocos brotes, estas cifras "
                   "son muy inestables; la evaluación formal requiere al menos un año de registros.")

    if not registros.empty:
        vista = registros[["id", "fecha_notificacion", "region", "comuna", "alimento", "prob_real", "nivel",
                           "conclusion", "diagnostico", "agente"]].copy()
        vista["region"] = vista["region"].map(nombre_region)
        vista["prob_real"] = (100 * vista["prob_real"]).round(0).astype(int).astype(str) + "%"
        vista = vista.astype(object).where(vista.notna(), "—")               # vacíos: "—" en vez de None
        st.dataframe(vista.rename(columns={"id": "Brote", "fecha_notificacion": "Notificación", "region": "Región",
                                           "comuna": "Comuna", "alimento": "Alimento", "prob_real": "Probabilidad",
                                           "nivel": "Nivel", "conclusion": "Conclusión",
                                           "diagnostico": "Diagnóstico", "agente": "Agente"}),
                     hide_index=True, width="stretch")
        st.download_button("Descargar registro (CSV)", registros.drop(columns="entrada").to_csv(index=False).encode("utf-8-sig"),
                           file_name="registro_predicciones.csv", mime="text/csv")      # RF09

if REG.tipo_base(motor) == "PostgreSQL":
    st.caption("Los registros se guardan en una base de datos PostgreSQL externa, separada de la aplicación: "
               "se conservan aunque la aplicación se reinicie o se vuelva a publicar.")
else:
    st.caption("Los registros se guardan en un archivo SQLite local (modo de ejecución en un computador). "
               "En la nube se usa una base PostgreSQL externa para que no se pierdan.")
