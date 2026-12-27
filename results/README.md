Figuras y tablas generadas por los notebooks y scripts (se guardan automáticamente al ejecutarlos).

- `figuras/`: gráficos en PNG.
- `tablas/`: tablas en CSV. El número inicial indica el notebook que las genera (01 a 04). Las que empiezan con 05 vienen de:
  - `05_busqueda_*`, `05_efecto_*`, `05_redes_*` y `05_diferencias_*`: notebook 05.
  - `05_umbral_*`, `05_vc_*` y `05_niveles_*`: `scripts/entrenar_modelo.py`.
  - `05_prueba_carga*`: `scripts/prueba_carga.py`.
  - Las demás `05_prueba_*`: `scripts/evaluar_prueba.py`.
- `verificacion_reproducibilidad.txt`: salida de `scripts/evaluar_prueba.py` en un segundo equipo.
