"""Pantalla «Acerca del sistema»: arquitectura, modelo y uso responsable."""
import streamlit as st

from comun import PR, cargar_modelo, conectar_registro, porcentaje
from src import registro as REG

art = cargar_modelo()

st.title("Acerca del sistema")
st.markdown("Herramienta de apoyo para priorizar la investigación de brotes de enfermedades transmitidas por "
            "alimentos (ETA). Estima, **al momento de la notificación**, la probabilidad de que un brote llegue a "
            "**diagnóstico específico** (agente identificado). Proyecto del curso Aprendizaje de Máquinas "
            "(ACIF104), Universidad Andrés Bello.")

st.subheader("Arquitectura")
c1, c2, c3, c4 = st.columns(4)
with c1.container(border=True):
    st.markdown("**Frontend**  \nStreamlit (`app/`)")
    st.caption("Formulario validado, resultado con dos escenarios y SHAP, panel histórico y monitoreo.")
with c2.container(border=True):
    st.markdown("**Backend**  \nMódulos de Python (`src/`)")
    st.caption("Preparación de variables, predicción calibrada, explicación SHAP y registro.")
with c3.container(border=True):
    st.markdown(f"**Modelo v{art['version']}**  \n`modelos/{PR.RUTA_MODELO.name}`")
    st.caption(f"Random Forest con ponderación de clases y calibración de Platt, entrenado con brotes "
               f"{art['anios_entrenamiento']} ({art['fecha_entrenamiento']}).")
with c4.container(border=True):
    st.markdown(f"**Datos y monitoreo**  \n{REG.tipo_base(conectar_registro())}")
    st.caption("Registro de cada predicción con su fecha y versión, y de su resultado real.")

st.subheader("Cómo se calcula la probabilidad")
st.markdown(
    f"""1. El formulario recoge solo variables conocidas al notificar: fechas, lugar y alimento sospechoso.
2. El backend construye las mismas 15 variables del entrenamiento, incluida la **tasa histórica de diagnóstico
   de la región**, calculada con los años anteriores.
3. El Random Forest estima la probabilidad y la **calibración de Platt** la lleva a la escala real: un 20%
   significa que cerca de 2 de cada 10 brotes similares llegan a diagnóstico específico.
4. Se calcula también la probabilidad con un **nivel de investigación de referencia** (percentil 75 de las
   tasas regionales, {porcentaje(art['referencia_tasa'])}), para separar el efecto de la región del efecto del brote.
5. **SHAP** descompone la probabilidad en la contribución de cada variable.""")

st.subheader("Desempeño y niveles")
st.markdown(
    f"""- **Nivel alto (≥ {porcentaje(art['niveles']['alto'])}):** umbral con margen, elegido con validación cruzada
  temporal para detectar el 75% de los brotes con diagnóstico específico. RNF05 exige al menos el 70%; los
  5 puntos extra absorben la variación entre años.
- **Nivel medio ({porcentaje(art['niveles']['medio'])} a {porcentaje(art['niveles']['alto'])})** y **bajo
  (< {porcentaje(art['niveles']['medio'])})**.
- Validación cruzada temporal 2019–2025: AUC-PR de {art['metricas_vc']['auc_pr']:.3f} y puntaje de Brier de
  {art['metricas_vc']['brier']:.3f}. El detalle por año está en «Resultado real y monitoreo».""")

st.subheader("Uso responsable")
st.markdown("""- Es un **apoyo a la priorización**: no reemplaza el criterio del profesional ni recomienda dejar de
  investigar un brote.
- La probabilidad corresponde a un brote **que se confirme como ETA**.
- No se registran datos personales ni la identificación de establecimientos.
- El modelo se debe **reentrenar cada año** con la nueva base del DEIS (`scripts/entrenar_modelo.py`).""")

st.caption("Código fuente: github.com/FranciscoLopez27/acif104_s9_equipo5")
