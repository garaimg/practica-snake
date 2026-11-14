# Diario de iteraciones · REINFORCE en el Snake

## Integrantes del grupo: Xabat Maortua, Garai Martínez de Santos, Mikel Hernández y Markel Crespo <br> 
Uso de asistentes de IA (para qué y en qué partes):
- Claude Code (Anthropic): script `itera.sh` y plantillas de `DIARIO.md` e `INFORME.md`. Además, se ha utilizado como asistente de ayuda para completar el código:.

## Reglas

- Cada iteración cambia **una sola cosa** respecto a otra anterior: la observación, la recompensa, un hiperparámetro, el baseline…
- La ficha se rellena **antes de lanzar** hasta la predicción incluida. El resultado y la decisión se escriben después.
- Se lanza con `./itera.sh itNN_nombre <argumentos>`: hace un commit de la ficha **antes** de entrenar (prueba de que la predicción es previa), entrena, genera `tabla_diario.md` y hace commit de los logs. Al terminar la ficha: `./itera.sh --cerrar itNN_nombre`.
- **Explorar barato**: 2 semillas y 100 000 pasos. **Confirmar caro**: solo las 2–3 configuraciones finales, con 5 semillas y 200 000 pasos.
- Una iteración que no mejora, bien analizada, vale lo mismo que una que mejora.

Iteraciones obligatorias: (1) observación original; (2) al menos una observación propia; (3) ablación de un rasgo; (4) con y sin baseline (5 semillas); (5) A2C y PPO con el diseño final (5 semillas).

## Comprobaciones previas

- Política aleatoria en el Snake (`python snake_env.py`, 50 partidas): 0,02 manzanas por partida, 4,4 pasos de media, 98 % de las partidas acaban por «cuerpo» (49 de 50; con acciones absolutas, 1 de cada 4 acciones es ir hacia atrás contra el cuello). Es el suelo.
- `--check`: TODO 1–5 OK (valores de `reward_to_go`, formas, signo de la pérdida, el actor no entrena al crítico). TODO 6 y 7: diseño de tamaño 18 en [0, 1] y recompensa finita.
- CartPole (`--env CartPole-v1 --seeds 0 --steps 50000`): sin baseline, retorno de evaluación 9 → 110 → 409 → **500** (30 k pasos) → 377; con baseline, 9 → 147 → 462 → 478 → 482 → 371. Los dos aprenden (máximo 500); la caída final es la inestabilidad típica de REINFORCE con `lr` fijo. El algoritmo funciona: si algo no aprende en el Snake, será el diseño.
- Comprobación de la recompensa propia: tres vueltas a un cuadrado de 2×2 (12 pasos) suman +0,035 de shaping sin descontar (≈ 0; descontado telescopa exactamente). Con el «distance» del entorno también suma 0 sin descontar, pero con γ < 1 acercarse (+0,1) y luego alejarse (−0,99·0,1) da retorno descontado positivo: se puede explotar.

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

**Hipótesis.** La aleatoria muere casi siempre por «cuerpo» al girar hacia atrás. La observación original (cabeza absoluta, Δ a la manzana, longitud, últimas 30 acciones) contiene la última acción, así que la dirección actual sí es deducible y el agente debería aprender pronto a no ir hacia atrás. Las paredes solo se pueden inferir de la posición absoluta (hay que aprender una función umbral de x e y por cada borde), y el cuerpo, más allá del cuello, no se ve en absoluto. El Δ a la manzana es directo: debería aprender a ir hacia ella. Pensamos que lo que le limitará es no saber si el siguiente paso es mortal.

**Cambio.** Ninguno: punto de partida.

```
./itera.sh it01_original --obs original --reward sparse --seeds 0,1 --steps 100000
```

**Predicción** (antes de lanzar). Manzanas ≈ 1–2; la causa de fin pasará de «cuerpo» (aleatoria) a sobre todo «pared», porque el Δ empuja hacia la manzana pero no hay ningún rasgo que diga «delante hay un borde». Con 30 acciones de historial (35 entradas, casi todas ruido para decidir) esperamos una curva lenta y ruidosa.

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
