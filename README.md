# practica-snake

## Integrantes del grupo: Xabat Maortua, Garai Martínez de Santos, Mikel Hernández y Markel Crespo <br> 

REINFORCE (con y sin baseline) en el Snake de la Unidad 3, comparado con A2C y PPO de SB3 con el mismo diseño.

- `INFORME.md` / `INFORME.pdf`: informe.
- `DIARIO.md`: diario de iteraciones (hipótesis, predicción, resultado y decisión); `tabla_diario.md`, tabla resumen.
- `lab_3_3_reinforce.py` (TODO 1–5) y `snake_design.py` (TODO 6–7: observación y recompensa).
- `logs/lab_3_3/<iteración>/seed_<k>/`: `config.json` y `evaluations.npz` de cada entrenamiento; `policy.pt` del modelo final (`it07_final`).

## Reproducir

Desde esta carpeta, con las dependencias de `requirements.txt` (Python 3.10–3.12):

```bash
python lab_3_3_reinforce.py --check
```

```bash
python lab_3_3_reinforce.py --obs custom --reward custom --seeds 0-4 --steps 200000 --tag it07_final_repro
```

Los argumentos de cada iteración están en su ficha de `DIARIO.md` (A2C/PPO: `lab_3_3_referencia_sb3.py`). Las iteraciones se lanzaron con `./itera.sh`, que además hace los commits de ficha y resultados y no deja reutilizar un tag que ya tenga logs.

Tabla del diario y figuras a partir de los logs:

```bash
python diario.py logs/lab_3_3 --out tabla_diario.md
```

```bash
python plot_results.py logs/lab_3_3 --metric score --configs it07_final,it08_final_baseline,it09_ref_a2c,it09_ref_ppo --title "Diseño final · 5 semillas · 200 000 pasos" --out figuras/resultados_finales.png
```

```bash
python plot_results.py logs/lab_3_3 --metric score --configs it01_original,it02_custom,it03_sin_espacio,it04_reward_custom,it05_baseline,it06_cola --title "Exploración · 2 semillas · 100 000 pasos" --out figuras/exploracion.png
```

Ver jugar al modelo final:

```bash
python lab_3_3_reinforce.py --obs custom --reward custom --watch logs/lab_3_3/it07_final/seed_0/policy.pt
```
