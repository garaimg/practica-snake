# Diario de iteraciones · REINFORCE en el Snake

## Integrantes del grupo: Xabat Maortua, Garai Martínez de Santos, Mikel Hernández y Markel Crespo <br> 
Uso de asistentes de IA (para qué y en qué partes):
- Claude Code (Anthropic): script `itera.sh` y plantillas de `DIARIO.md` e `INFORME.md`. Además, se ha utilizado como asistente de ayuda para completar el código.

## Reglas

- Cada iteración cambia **una sola cosa** respecto a otra anterior: la observación, la recompensa, un hiperparámetro, el baseline…
- La ficha se rellena **antes de lanzar** hasta la predicción incluida. El resultado y la decisión se escriben después.
- Se lanza con `./itera.sh itNN_nombre <argumentos>`: hace un commit de la ficha **antes** de entrenar (prueba de que la predicción es previa), entrena, genera `tabla_diario.md` y hace commit de los logs. Al terminar la ficha: `./itera.sh --cerrar itNN_nombre`.
- **Explorar barato**: 2 semillas y 100 000 pasos. **Confirmar caro**: solo las 2–3 configuraciones finales, con 5 semillas y 200 000 pasos.
- Una iteración que no mejora, bien analizada, vale lo mismo que una que mejora.

Iteraciones obligatorias: (1) observación original; (2) al menos una observación propia; (3) ablación de un rasgo; (4) con y sin baseline (5 semillas); (5) A2C y PPO con el diseño final (5 semillas).

## Comprobaciones previas

- Política aleatoria en el Snake (`python snake_env.py`, 50 partidas): 0,02 manzanas por partida, 3,6 pasos de media, 100 % de las partidas acaban por «cuerpo» (con acciones absolutas, 1 de cada 4 acciones es ir hacia atrás contra el cuello). Es el suelo.

## Plan orientativo (se reescribe según lo que salga)

| # | Tag | Cambio respecto a | Para qué |
|---|---|---|---|
| 1 | `it01_original` | — | Punto de partida obligatorio |
| 2 | `it02_custom` | it01: `--obs custom` | Observación relativa a la cabeza (peligro, manzana, dirección, espacio, longitud, hambre) |
| 3 | `it03_sin_<rasgo>` | it02: quitar un rasgo de `FEATURES` | Ablación: cuánto aporta el rasgo (elegid según las causas de fin de it02) |
| 4 | `it04_…` | la mejor anterior: una variable | p. ej. `--reward custom` (shaping por potencial) si muere de hambre, o `--batch-episodes`/`--lr` si la curva es ruidosa |
| 5 | `it05_baseline` | la mejor anterior: `--baseline` | Reducir varianza del gradiente |
| 6 | `it06_…` | libre | Atacar la causa de fin dominante que quede |
| 7 | `it07_final` | — | Confirmación: 5 semillas, 200 000 pasos, sin baseline |
| 8 | `it08_final_baseline` | it07: `--baseline` | Confirmación con baseline |
| 9 | `it09_ref` | it07: A2C y PPO de SB3 | Referencia, mismo diseño y presupuesto |

## Tabla resumen

Se regenera en `tabla_diario.md` en cada `./itera.sh`; pegad aquí la versión final:

(pendiente)

---

## Iteración 1 · `it01_original`

**Hipótesis.** (¿Qué limita al agente? Mirar antes cómo acaba la política aleatoria y la observación original: posición absoluta, Δ a la manzana, longitud y las últimas 30 acciones. ¿Puede saber el agente si el siguiente paso es mortal?)

**Cambio.** Ninguno: punto de partida.

```
./itera.sh it01_original --obs original --reward sparse --seeds 0,1 --steps 100000
```

**Predicción** (antes de lanzar). Manzanas ≈ … ; partidas que acabarán sobre todo por … porque …

**Resultado.** (fila de `tabla_diario.md` + lo que se ve con `--watch`)

**Decisión.**

---

## Iteración 2 · `it02_custom`

**Hipótesis.**

**Cambio.** `--obs custom` (observación de `snake_design.py`, 18 valores en [0, 1]). Rasgos calculados declarados: «espacio» = casillas libres en línea recta en cada dirección (permitido por las reglas; no es búsqueda ni recomienda acciones).

```
./itera.sh it02_custom --obs custom --reward sparse --seeds 0,1 --steps 100000
```

**Predicción.**

**Resultado.**

**Decisión.**

---

## Iteración 3 · `it03_…`

**Hipótesis.**

**Cambio.** Quitar el rasgo «…» de `SnakeObservation.FEATURES` (el cambio de código queda en `obs_code` de `config.json`).

```
./itera.sh it03_… --obs custom --reward sparse --seeds 0,1 --steps 100000
```

**Predicción.**

**Resultado.**

**Decisión.**

---

(Copiar la ficha para cada iteración nueva.)
