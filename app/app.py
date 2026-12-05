"""Priorización ETA: aplicación en Streamlit (frontend).

Estima, al notificar un brote de enfermedad transmitida por alimentos, la probabilidad de que llegue a
diagnóstico específico, como apoyo a la priorización de la investigación en las SEREMI de Salud.
Ejecutar desde la raíz del repositorio:  streamlit run app/app.py"""
import streamlit as st

from comun import cargar_explicador, cargar_modelo

st.set_page_config(page_title="Priorización ETA", page_icon="🧪", layout="wide")

art = cargar_modelo()
with st.spinner("Preparando el modelo y su explicador (solo la primera vez)…"):
    # se prepara al abrir la aplicación, no en la primera consulta (RNF03)
    cargar_explicador()          

paginas = [
    st.Page("paginas/registrar.py", title="Registrar brote", icon="📝", default=True),
    st.Page("paginas/panel.py", title="Panel histórico", icon="📊"),
    st.Page("paginas/monitoreo.py", title="Resultado real y monitoreo", icon="📈"),
    st.Page("paginas/acerca.py", title="Acerca del sistema", icon="ℹ️"),
]
navegacion = st.navigation(paginas)

with st.sidebar:
    st.markdown("**Priorización ETA**  \nApoyo a la investigación de brotes")
    st.caption(f"Modelo v{art['version']}: Random Forest con ponderación de clases y calibración de Platt, "
               f"entrenado con brotes {art['anios_entrenamiento']}.")
    st.caption("Proyecto ACIF104 · Universidad Andrés Bello. Herramienta de apoyo: no reemplaza el criterio "
               "del profesional a cargo.")

navegacion.run()
