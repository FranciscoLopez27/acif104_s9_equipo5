"""Pantalla «Panel histórico» (RF07): brotes y diagnóstico específico por año, región, mes y alimento."""
import streamlit as st

from comun import cargar_datos, cargar_modelo, nombre_region, porcentaje

art = cargar_modelo()
datos = cargar_datos(solo_confirmados=False)                 # todos los brotes con diagnóstico registrado
datos = datos.assign(Región=datos["Región de consumo"].map(nombre_region))

st.title("Panel histórico de brotes")
st.caption("Base de brotes de ETA del DEIS con diagnóstico registrado. Datos reales, sin información personal.")

# ---------------------------------------------------------------- filtros
c1, c2 = st.columns([2, 3])
regiones = ["Todas las regiones"] + sorted(datos["Región"].unique())
region = c1.selectbox("Región", regiones)
anio_min, anio_max = int(datos["Año estadistico"].min()), int(datos["Año estadistico"].max())
desde, hasta = c2.slider("Años", anio_min, anio_max, (anio_min, anio_max))

sel = datos[datos["Año estadistico"].between(desde, hasta)]
if region != "Todas las regiones":
    sel = sel[sel["Región"] == region]

# ---------------------------------------------------------------- indicadores
c1, c2, c3 = st.columns(3)
c1.metric("Brotes con diagnóstico", f"{len(sel):,}".replace(",", "."))
c2.metric("Con diagnóstico específico", porcentaje(sel.y.mean()) if len(sel) else "—")
ultimo = sel[sel["Año estadistico"] == sel["Año estadistico"].max()] if len(sel) else sel
c3.metric(f"Último año ({int(ultimo['Año estadistico'].max())})" if len(ultimo) else "Último año",
          f"{len(ultimo):,}".replace(",", "."),
          help="Brotes del último año del período elegido y su porcentaje de diagnóstico específico.")
if len(ultimo):
    c3.caption(f"{porcentaje(ultimo.y.mean())} con diagnóstico específico")

# ---------------------------------------------------------------- por año
por_anio = (sel.groupby("Año estadistico").agg(Brotes=("y", "size"), especifico=("y", "mean"))
            .rename(columns={"especifico": "% específico"}))
por_anio["% específico"] = (100 * por_anio["% específico"]).round(1)
por_anio.index = por_anio.index.astype(str)

c1, c2 = st.columns(2)
with c1.container(border=True):
    st.subheader("Brotes por año")
    st.bar_chart(por_anio["Brotes"], color="#8d99ae", height=280)
with c2.container(border=True):
    st.subheader("% con diagnóstico específico por año")
    st.line_chart(por_anio["% específico"], color="#2a6f97", height=280)
    st.caption(f"Promedio del período: {porcentaje(sel.y.mean()) if len(sel) else '—'}. "
               "El volumen de brotes casi se duplica desde 2023.")

# ---------------------------------------------------------------- por región
with st.container(border=True):
    st.subheader("Diferencias regionales")
    base = datos[datos["Año estadistico"].between(desde, hasta)]
    tabla = (base.groupby("Región").agg(Brotes=("y", "size"), especifico=("y", "mean"))
             .assign(especifico=lambda t: (100 * t["especifico"]).round(1)))
    tasas = {nombre_region(r): 100 * t for r, t in art["tasas"]["por_region"].items()}
    tabla["Tasa histórica usada por el modelo (%)"] = tabla.index.map(tasas).round(1)
    tabla = tabla.rename(columns={"especifico": "% específico"}).sort_values("% específico", ascending=False)
    st.dataframe(tabla, width="stretch",
                 column_config={"% específico": st.column_config.ProgressColumn(
                     "% específico", format="%.1f%%", min_value=0, max_value=100)})
    st.caption("La diferencia de hasta diez veces entre regiones refleja en parte la capacidad de investigación de "
               "cada una. Por eso la tasa histórica regional es la variable más influyente del modelo y la "
               "aplicación muestra también la probabilidad con un nivel de investigación de referencia.")

# ---------------------------------------------------------------- por mes y alimento
c1, c2 = st.columns(2)
with c1.container(border=True):
    st.subheader("Estacionalidad")
    por_mes = sel.groupby("mes").agg(Brotes=("y", "size"))
    por_mes.index = por_mes.index.astype(int).rename("Mes (1 = enero)")
    st.bar_chart(por_mes, color="#e07a1f", height=260)
    st.caption("Brotes por mes de notificación. La temporada estival (diciembre a marzo) concentra más brotes.")
with c2.container(border=True):
    st.subheader("Grupos de alimento más frecuentes")
    por_alim = (sel.groupby("Grupo Alimento Sospechoso").agg(Brotes=("y", "size"), especifico=("y", "mean"))
                .sort_values("Brotes", ascending=False).head(8))
    por_alim["% específico"] = (100 * por_alim.pop("especifico")).round(1)
    st.dataframe(por_alim, width="stretch")
