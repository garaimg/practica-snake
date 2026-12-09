# Diario de iteraciones · REINFORCE en el Snake

## Integrantes del grupo: Xabat Maortua, Garai Martínez de Santos, Mikel Hernández y Markel Crespo <br> 
Uso de asistentes de IA (para qué y en qué partes):
- Claude Code (Anthropic): script `itera.sh` y plantillas de `DIARIO.md` e `INFORME.md`; código de los TODO 1–4 de `lab_3_3_reinforce.py` (`PolicyNet`, `reward_to_go`, `collect_episode` y `policy_loss` sin baseline); corrección en `plot_results.py` de la alineación de las semillas, que dejaba fuera de las figuras la última evaluación; GIF del modelo final (`figuras/it07_seed0.gif`) y regeneración de `INFORME.pdf` con las figuras corregidas.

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

## Plan (reescrito con las iteraciones que se hicieron)

| # | Tag | Cambio respecto a | Para qué |
|---|---|---|---|
| 1 | `it01_original` | — | Punto de partida obligatorio |
| 2 | `it02_custom` | it01: `--obs custom` | Observación relativa a la cabeza (peligro, manzana, dirección, espacio, longitud, hambre) |
| 3 | `it03_sin_espacio` | it02: quitar «espacio» de `FEATURES` | Ablación del rasgo calculado, el único que ve el cuerpo a distancia (it02 muere por «cuerpo») |
| 4 | `it04_reward_custom` | it02: `--reward custom` | Shaping por potencial para acelerar el despegue (en it02 una semilla tardó 75 000 pasos) |
| 5 | `it05_baseline` | it04: `--baseline` | Reducir varianza del gradiente |
| 6 | `it06_cola` | it04: añadir el rasgo «cola» | Atacar la causa de fin dominante («cuerpo» al medir ≈ 18) |
| 7 | `it07_final` | it04: 5 semillas, 200 000 pasos | Confirmación del diseño final, sin baseline |
| 8 | `it08_final_baseline` | it07: `--baseline` | Confirmación con baseline |
| 9 | `it09_ref` | it07: A2C y PPO de SB3 | Referencia, mismo diseño y presupuesto |

## Tabla resumen

Se regenera en `tabla_diario.md` en cada `./itera.sh`; versión final:

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia respecto a la anterior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it01_original | REINFORCE | original | sparse | 2 | 100.080 | 0,17 | [0,08, 0,25] | 0,17 | 100 % | 0 % | 0 % | punto de partida |
| it02_custom | REINFORCE | custom | sparse | 2 | 100.188 | 10,67 | [3,83, 17,50] | 10,67 | 3 % | 78 % | 19 % | obs |
| it03_sin_espacio | REINFORCE | custom | sparse | 2 | 100.068 | 11,66 | [8,72, 14,60] | 11,66 | 0 % | 100 % | 0 % | código de la observación |
| it04_reward_custom | REINFORCE | custom | custom | 2 | 100.278 | 13,77 | [13,33, 14,20] | 13,77 | 0 % | 100 % | 0 % | recompensa, código de la observación |
| it05_baseline | REINFORCE + baseline | custom | custom | 2 | 100.373 | 12,44 | [12,22, 12,67] | 12,44 | 0 % | 100 % | 0 % | baseline |
| it06_cola | REINFORCE | custom | custom | 2 | 100.329 | 12,28 | [11,32, 13,23] | 12,28 | 1 % | 99 % | 0 % | baseline, código de la observación |
| it07_final | REINFORCE | custom | custom | 5 | 200.098 | 13,98 | [12,33, 15,41] | 14,39 | 0 % | 100 % | 0 % | código de la observación, pasos |
| it08_final_baseline | REINFORCE + baseline | custom | custom | 5 | 200.322 | 13,96 | [12,50, 15,64] | 13,59 | 0 % | 100 % | 0 % | baseline |
| it09_ref_a2c | A2C | custom | custom | 5 | 200.000 | 20,30 | [18,87, 21,79] | 20,40 | 0 % | 100 % | 0 % | algoritmo |
| it09_ref_ppo | PPO | custom | custom | 5 | 200.704 | 24,51 | [21,60, 26,71] | 25,45 | 0 % | 100 % | 0 % | algoritmo |

Notas sobre la columna «Cambia» (compara con la fila anterior, no con la referencia de cada iteración): it04 se compara con it02 (solo cambia la recompensa; la observación se restauró tras la ablación de it03); it06 se compara con it04 (solo añade «cola»); it07 es it04 con 5 semillas y 200 000 pasos. Cada iteración cambia una sola cosa respecto a su referencia.

Figuras: `figuras/exploracion.png` (it01–it06) y `figuras/resultados_finales.png` (it07–it09).

---

## Iteración 1 · `it01_original`

**Hipótesis.** La aleatoria muere casi siempre por «cuerpo» al girar hacia atrás. La observación original (cabeza absoluta, Δ a la manzana, longitud, últimas 30 acciones) contiene la última acción, así que la dirección actual sí es deducible y el agente debería aprender pronto a no ir hacia atrás. Las paredes solo se pueden inferir de la posición absoluta (hay que aprender una función umbral de x e y por cada borde), y el cuerpo, más allá del cuello, no se ve en absoluto. El Δ a la manzana es directo: debería aprender a ir hacia ella. Pensamos que lo que le limitará es no saber si el siguiente paso es mortal.

**Cambio.** Ninguno: punto de partida.

```
./itera.sh it01_original --obs original --reward sparse --seeds 0,1 --steps 100000
```

**Predicción** (antes de lanzar). Manzanas ≈ 1–2; la causa de fin pasará de «cuerpo» (aleatoria) a sobre todo «pared», porque el Δ empuja hacia la manzana pero no hay ningún rasgo que diga «delante hay un borde». Con 30 acciones de historial (35 entradas, casi todas ruido para decidir) esperamos una curva lenta y ruidosa.

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it01_original | REINFORCE | original | sparse | 2 | 100.080 | 0,17 | [0,08, 0,25] | 0,17 | 100 % | 0 % | 0 % |

Curvas de evaluación (manzanas): semilla 0: 0 → 0,05 → 0,05 → 0,05 → 0,15; semilla 1: 0 → 0 → 0,20 → 0,35 → 0,20. Jugando 50 partidas con la política final (en lugar de `--watch`): 0,12 y 0,22 manzanas (máximo 2), unos 28 pasos por partida, el **100 %** muere contra la pared con longitud ≈ 3, nunca hay bucles y solo el **46 %** de los pasos acerca a la manzana (lo mismo que moverse al azar).

Acertamos la causa de fin (de «cuerpo» a «pared») pero fallamos por mucho las manzanas (0,17 frente a 1–2). Lo único que aprende es a **no girar hacia atrás** (0 % de «cuerpo», frente al 98 % de la aleatoria; la última acción está en el historial). No ha aprendido a seguir la manzana aunque el Δ está en la observación: con recompensa sparse, una manzana es un suceso rarísimo (≈ 0,02 por partida al principio) y casi todo el gradiente viene del −1 de morir, que no depende de dónde esté la manzana. Las paredes, inferibles solo con umbrales sobre x e y absolutas, no las aprende en 100 000 pasos.

**Decisión.** El cuello de botella es la observación: el agente no puede saber de forma directa si el siguiente paso es mortal, ni hacia qué acción está la manzana. Pasamos a la observación propia (it02), manteniendo la recompensa sparse para que solo cambie una cosa.

---

## Iteración 2 · `it02_custom`

**Hipótesis.** it01 muere siempre contra la pared y no sigue la manzana. Si la observación dice directamente, para cada acción absoluta, si la casilla de destino es mortal («peligro») y si la manzana está en esa dirección («manzana»), la política solo tiene que aprender una relación casi lineal entre cada rasgo y su acción, en lugar de umbrales sobre coordenadas absolutas. Esperamos que deje de morir contra la pared y empiece a comer; al crecer, el límite pasará a ser su propio cuerpo, que solo ve a un paso (y en línea recta con «espacio»).

**Cambio.** `--obs custom` (observación de `snake_design.py`, 18 valores en [0, 1]). Rasgos calculados declarados: «espacio» = casillas libres en línea recta en cada dirección (permitido por las reglas; no es búsqueda ni recomienda acciones).

```
./itera.sh it02_custom --obs custom --reward sparse --seeds 0,1 --steps 100000
```

**Predicción.** Manzanas ≈ 4–8 (un salto de un orden de magnitud respecto a it01). La «pared» bajará por debajo del 30 % y la causa de fin dominante será «cuerpo» (encerrarse al crecer), con algo de «hambre» (bucles sin comer, porque la recompensa sparse no castiga deambular). Las partidas serán mucho más largas, así que con el mismo presupuesto habrá menos actualizaciones: la curva puede crecer despacio al final.

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it02_custom | REINFORCE | custom | sparse | 2 | 100.188 | 10,67 | [3,83, 17,50] | 10,67 | 3 % | 78 % | 19 % |

Curvas (manzanas): semilla 0: 0 → 1,0 → **19,05** → 16,45 → 17,00 (despega entre 25 k y 50 k pasos y se estanca); semilla 1: 0,05 → 0,40 → 1,00 → 1,75 → **8,75** (despega tarde y sigue subiendo al final). Con 50 partidas de la política final: semilla 0, 15,9 manzanas (máximo 32), 98 % «cuerpo» con longitud media 19 al morir y el 95 % de los pasos acercan a la manzana; semilla 1, 8,3 manzanas (máximo 19), 100 % «cuerpo» con longitud 11 y el 84 % de los pasos acercan.

Superamos la predicción (10,7 frente a 4–8): pasar de 0,17 a 10,7 manzanas cambiando solo la observación confirma que el límite de it01 era lo que el agente podía ver. La «pared» casi desaparece (3 %) y la causa de fin dominante es el «cuerpo», como esperábamos. El 19 % de «hambre» de la tabla viene de las evaluaciones intermedias de la semilla 1 (todavía aprendiendo); las políticas finales ya casi no mueren de hambre (2 % de partidas con bucles). Ojo con la varianza entre semillas: el IC [3,8, 17,5] es enorme con 2 semillas, y la semilla 1 aún no había convergido.

**Decisión.** La observación propia es la base de aquí en adelante. Ahora la serpiente muere al encerrarse con su cuerpo; el único rasgo que ve el cuerpo más allá de la casilla vecina es «espacio» (casillas libres en línea recta). Es también el rasgo calculado que hemos declarado, así que la ablación más informativa es quitarlo (it03).

---

## Iteración 3 · `it03_sin_espacio`

**Hipótesis.** «Peligro» solo dice si la casilla vecina es mortal; «espacio» añade cuánto sitio libre hay en línea recta en cada dirección. Si el agente lo usa, debería servirle para no meterse en pasillos cortos cuando es largo, que es justo como muere en it02 (98–100 % «cuerpo», longitud 11–19). Quitándolo, esperamos que muera antes por «cuerpo». Pero es posible que con 100 000 pasos el agente aún no haya aprendido a usarlo y que la diferencia quede dentro del ruido entre semillas.

**Cambio.** Quitar el rasgo «espacio» de `SnakeObservation.FEATURES` (observación de 18 → 14 valores; el cambio de código queda en `obs_code` de `config.json`). Todo lo demás igual que it02.

```
./itera.sh it03_sin_espacio --obs custom --reward sparse --seeds 0,1 --steps 100000
```

**Predicción.** Manzanas ≈ 6–9 (algo por debajo de it02), muriendo aún más por «cuerpo» y a menor longitud. Con 2 semillas y un IC de ±7 en it02, no esperamos que la diferencia sea concluyente: si sale dentro del ruido, nos quedaremos con «espacio» por el argumento de diseño (es lo único que ve el cuerpo a distancia) y lo comprobaremos al final con 5 semillas solo si sobra presupuesto.

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it02_custom | REINFORCE | custom | sparse | 2 | 100.188 | 10,67 | [3,83, 17,50] | 10,67 | 3 % | 78 % | 19 % |
| it03_sin_espacio | REINFORCE | custom (sin «espacio») | sparse | 2 | 100.068 | 11,66 | [8,72, 14,60] | 11,66 | 0 % | 100 % | 0 % |

Curvas (manzanas): semilla 0: 0 → 3,85 → 7,65 → 8,00 → 10,50; semilla 1: 0,15 → 2,65 → 14,70 → 14,30 → 14,80. Con 50 partidas de la política final: 14,5 y 15,9 manzanas (máximos 33 y 29), 100 % «cuerpo» con longitud 17,5 y 18,9 al morir, el 92–94 % de los pasos acercan a la manzana y no hay bucles.

Fallamos la predicción: sin «espacio» no empeora, y hasta sale algo mejor (11,7 frente a 10,7), aunque dentro del ruido (los IC se solapan casi por completo). Muere igual que it02: siempre por «cuerpo» y a la misma longitud (≈ 18). Es decir, **con 100 000 pasos el agente no usa «espacio» para evitar encerrarse**: su estrategia es ir derecho a la manzana (> 90 % de los pasos la acercan) y eso basta hasta medir unas 18 casillas, con o sin ese rasgo. Además, las dos semillas despegan pronto (2,6–3,9 manzanas a 25 k pasos), mientras que en it02 la semilla 1 tardó mucho: con 4 entradas menos la red tiene menos que aprender, pero con 2 semillas no podemos separar eso de la suerte de la semilla.

**Decisión.** Mantenemos «espacio», como dijimos en la predicción que haríamos si la diferencia quedaba dentro del ruido. Así no decidimos a posteriori con 2 semillas. Queda anotado como resultado: es un rasgo que el agente aún no aprovecha, y la limitación real (encerrarse con el cuerpo al crecer) no la resuelve la información en línea recta; lo retomamos en «Límites» del informe. Volvemos a la observación de it02 (`obs_code` 92d00a7e, idéntico) para la siguiente iteración.

---

## Iteración 4 · `it04_reward_custom`

**Hipótesis.** En it02 e it03 el agente ya no muere de hambre en las políticas finales, así que no esperamos que el shaping arregle la causa de fin (el «cuerpo»). Donde sí puede ayudar es en el **despegue**: con recompensa sparse, al principio una manzana es un suceso rarísimo (0,02 por partida) y todo el gradiente viene del −1 de morir. Eso explica que la semilla 1 de it02 tardara 75 000 pasos en despegar. El shaping por potencial (Φ = −distancia/(2n), F = γΦ(s′) − Φ(s)) da señal en cada paso desde el principio, sin cambiar la política óptima ni poderse explotar dando vueltas (comprobado en «Comprobaciones previas»). Esperamos un despegue más temprano y regular entre semillas, con un rendimiento final parecido.

**Cambio.** `--reward custom` (shaping por potencial de `snake_design.py`) respecto a it02: misma observación de 18 valores (se restaura «espacio»), mismos hiperparámetros. En `tabla_diario.md`, la columna «Cambia» comparará con la fila anterior (it03) y mostrará dos cosas (código de la observación y recompensa); respecto a it02, que es su referencia, solo cambia la recompensa.

```
./itera.sh it04_reward_custom --obs custom --reward custom --seeds 0,1 --steps 100000
```

**Predicción.** A 25 000 pasos las dos semillas tendrán ya más de 3 manzanas (en it02: 1,0 y 0,4). Al final, manzanas ≈ 12–16, por encima de it02 sobre todo porque la semilla lenta despegará antes, y con un IC más estrecho. La causa de fin seguirá siendo casi toda «cuerpo»: el shaping empuja a ir derecho a la manzana, que es precisamente lo que acaba encerrándolo.

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it02_custom | REINFORCE | custom | sparse | 2 | 100.188 | 10,67 | [3,83, 17,50] | 10,67 | 3 % | 78 % | 19 % |
| it04_reward_custom | REINFORCE | custom | custom | 2 | 100.278 | 13,77 | [13,33, 14,20] | 13,77 | 0 % | 100 % | 0 % |

Curvas (manzanas): semilla 0: 0 → **13,10** → 12,85 → 14,20 → 12,95; semilla 1: 0,05 → **15,30** → 12,50 → 14,65 → 15,45. Con 50 partidas de la política final: 15,2 y 13,8 manzanas (máximos 28 y 31), 100 % «cuerpo» con longitud 18,2 y 16,8 al morir, el **98–99 %** de los pasos acercan a la manzana.

Acertamos la dirección, pero el efecto en el despegue fue mucho mayor de lo previsto: a 25 000 pasos las dos semillas ya están en 13–15 manzanas (predijimos > 3; en it02 tenían 1,0 y 0,4). El final (13,8) cae dentro del rango que predijimos (12–16), por encima de it02, y el IC se estrecha de ±7 a ±0,4: las dos semillas hacen lo mismo. La causa de fin sigue siendo 100 % «cuerpo», como esperábamos. Pero la curva **se aplana desde los 25 000 pasos**: el agente alcanza enseguida el techo de la estrategia «ir derecho a la manzana» (casi todos los pasos la acercan) y ahí se queda, encerrándose con su cuerpo al medir unas 17–18 casillas.

**Decisión.** Nos quedamos con la recompensa por potencial: el despegue rápido y la poca varianza entre semillas valen la pena, y no cambia la política óptima. El límite ya no es aprender a comer, sino la estrategia voraz que lleva a encerrarse. Siguiente iteración obligatoria: el baseline sobre it04.

---

## Iteración 5 · `it05_baseline`

**Hipótesis.** El baseline v̂(s) reduce la varianza del gradiente sin sesgarlo: cada acción se compara con lo que se esperaba en ese estado, no con la media del lote. Pero en it04 el problema ya no parece ser la varianza (las dos semillas coinciden y llegan al techo a los 25 000 pasos); el techo lo pone la estrategia voraz. Ahí el baseline poco puede hacer. Un posible efecto: v̂ puede aprender que los estados con poco espacio libre valen poco (antes de morir), y la ventaja negativa de entrar en ellos daría una señal más clara contra encerrarse. Sobre terminated/truncated: casi no hay muertes por hambre, así que el problema del objetivo no markoviano del crítico apenas debería notarse.

**Cambio.** `--baseline` (red de valor v̂ con su propio Adam, `--lr-value` 1e-3; se normaliza la ventaja) respecto a it04. Todo lo demás igual.

```
./itera.sh it05_baseline --obs custom --reward custom --baseline --seeds 0,1 --steps 100000
```

**Predicción.** Manzanas ≈ 13–16, dentro del ruido de it04, con el mismo techo de «cuerpo» a longitud ≈ 18. Si hay alguna diferencia, será una curva algo más estable tras el despegue (it04 oscila entre 12,5 y 15,5), no un techo más alto.

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it04_reward_custom | REINFORCE | custom | custom | 2 | 100.278 | 13,77 | [13,33, 14,20] | 13,77 | 0 % | 100 % | 0 % |
| it05_baseline | REINFORCE + baseline | custom | custom | 2 | 100.373 | 12,44 | [12,22, 12,67] | 12,44 | 0 % | 100 % | 0 % |

Curvas (manzanas): semilla 0: 0 → 12,30 → 12,15 → 11,20 → 13,30; semilla 1: 0,05 → 12,55 → 12,75 → 12,20 → 13,05. Con 50 partidas de la política final: 13,5 y 13,4 manzanas (máximos 28 y 30), 100 % «cuerpo» con longitud 16,5 y 16,4 al morir, el 98–99 % de los pasos acercan a la manzana.

La predicción acierta a medias: el techo es el mismo (despega igual de rápido, a 25 000 pasos ya está en 12,3–12,6, y muere igual, por «cuerpo», a longitud ≈ 16,5), y la curva es más estable (entre 11,2 y 13,3 frente a 12,5–15,5 de it04; las dos semillas casi idénticas). Pero queda algo por debajo del rango que predijimos (12,4 frente a 13–16) y de it04 (13,8). Los IC no se solapan, aunque con 2 semillas el bootstrap infravalora la incertidumbre; lo confirmaremos con 5 semillas en it07/it08. Una explicación posible: con el shaping la señal ya es densa y la normalización ya actúa como baseline constante, así que v̂ aporta poco en reducción de varianza y, mientras el crítico aprende, añade su propio ruido a la ventaja.

**Decisión.** El baseline no sube el techo: lo que limita es la estrategia voraz, no la varianza del gradiente. it04 (sin baseline) sigue siendo la mejor configuración y es la base de it06. La comparación con y sin baseline se hará en serio con 5 semillas (it07 frente a it08).

---

## Iteración 6 · `it06_cola`

**Hipótesis.** Desde it02 el agente muere siempre igual: va derecho a la manzana (98–99 % de los pasos la acercan) y, al medir unas 17–18 casillas, se mete en una zona cerrada por su propio cuerpo. Ni «peligro» (un paso) ni «espacio» (líneas rectas, que según it03 ni siquiera usa) le dicen **hacia dónde se va a abrir el hueco**. La casilla que se libera en cada paso es la punta de la cola: la estrategia clásica para sobrevivir es seguirla cuando no hay camino seguro a la manzana. Si la observación dice dónde está la cola respecto a la cabeza (4 valores, igual que «manzana»), el agente podría aprender a girar hacia ella cuando hay peligro. Es una descripción del estado (una posición), no una búsqueda ni una acción recomendada.

**Cambio.** Añadir el rasgo «cola» (4 valores: la punta de la cola está a la izquierda / derecha / abajo / arriba de la cabeza) a `SnakeObservation.FEATURES`: de 18 a 22 valores. Respecto a it04, que es su referencia (recompensa por potencial, sin baseline); en `tabla_diario.md`, la columna «Cambia» comparará con it05 y mostrará también «baseline».

```
./itera.sh it06_cola --obs custom --reward custom --seeds 0,1 --steps 100000
```

**Predicción.** No muy optimista: it03 mostró que con 100 000 pasos el agente no aprovecha la información que no le hace falta para comer, y la señal para aprender a seguir la cola es débil (solo importa en las partidas largas, cerca del final). Manzanas ≈ 13–16, dentro del ruido de it04. Si funciona, lo veremos en la longitud al morir (> 18) más que en la media de manzanas. La causa de fin seguirá siendo «cuerpo» casi al 100 %.

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it04_reward_custom | REINFORCE | custom | custom | 2 | 100.278 | 13,77 | [13,33, 14,20] | 13,77 | 0 % | 100 % | 0 % |
| it06_cola | REINFORCE | custom + «cola» | custom | 2 | 100.329 | 12,28 | [11,32, 13,23] | 12,28 | 1 % | 99 % | 0 % |

Curvas (manzanas): semilla 0: 0 → **0,55** → 8,50 → 10,95 → 14,50 (aún subiendo); semilla 1: 0 → **2,40** → 12,55 → 13,95 → 13,20. Con 50 partidas de la política final: 14,9 y 14,1 manzanas (máximos 36 y 27), 96–100 % «cuerpo» con longitud **18,0 y 17,1** al morir (it04: 18,2 y 16,8), el 96–98 % de los pasos acercan a la manzana.

Acertamos que la diferencia quedaría dentro del ruido (12,3 frente a 13,8, IC solapados con los de it02–it05), pero la señal que dijimos que buscaríamos no aparece: la longitud al morir es la misma que en it04 (≈ 17–18). El agente no aprende a seguir la cola: sigue yendo derecho a la manzana. Lo que sí cambia es el **despegue**: a 25 000 pasos tiene 0,55 y 2,40 manzanas, frente a 13–15 en it04 con la misma recompensa. Con 4 entradas más, que al principio no aportan nada para comer, la red tarda más en encontrar la relación «manzana → acción». Es lo mismo que intuimos en it03 al quitar «espacio» (despegue más temprano con menos entradas), ahora en sentido contrario.

**Decisión.** Descartamos «cola» y volvemos a la observación de it04 (18 valores; `obs_code` 92d00a7e, idéntico). Conclusión de it03 e it06: con REINFORCE y este presupuesto, añadir información sobre el cuerpo no rompe el techo de ≈ 17–18 casillas, porque el agente no tiene incentivo para usarla hasta que es largo, y eso pasa en pocas partidas y al final. Sería un problema de crédito a largo plazo y de exploración, más que de lo que el agente ve. **Diseño final: observación de 18 valores + recompensa por potencial (it04).** Pasamos a confirmar con 5 semillas y 200 000 pasos.

---

Las fichas de it07, it08 e it09 se escriben juntas, antes de lanzar ninguna de las tres: son la confirmación del diseño final y no dependen unas de otras.

## Iteración 7 · `it07_final`

**Hipótesis.** El diseño de it04 aprende en menos de 25 000 pasos y luego se queda en una meseta de ≈ 13–15 manzanas, limitado por encerrarse con el cuerpo. Doblar el presupuesto no debería romper esa meseta, solo estabilizarla. Con 5 semillas tendremos un IC fiable (el de 2 semillas infravalora la incertidumbre).

**Cambio.** Confirmación de it04: 5 semillas (0–4) y 200 000 pasos. Mismo diseño e hiperparámetros.

```
./itera.sh it07_final --obs custom --reward custom --seeds 0-4 --steps 200000
```

**Predicción.** Manzanas ≈ 13–16, con un IC 95 % de anchura ≈ 2–3 manzanas. Causa de fin ≈ 100 % «cuerpo». Todas las semillas despegarán antes de 50 000 pasos.

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it07_final | REINFORCE | custom | custom | 5 | 200.098 | 13,98 | [12,33, 15,41] | 14,39 | 0 % | 100 % | 0 % |

Manzanas por semilla (media de las 3 últimas evaluaciones): 15,4 · 14,4 · 10,9 · 13,4 · 15,8. Curvas: todas las semillas están ya entre 9,3 y 13,5 a 50 000 pasos y terminan entre 12,0 y 16,8; la semilla 2 baja de 12,8 a 10,1 a mitad y se recupera solo en parte. Muere siempre por «cuerpo», con una longitud ≈ 17 (manzanas + 3).

Viéndolo jugar (`--watch --gif`, semilla 0, `figuras/it07_seed0.gif`: 19 manzanas, 184 pasos): va a la manzana por el camino más corto en forma de L, sin rodeos ni bucles. Al final sube pegado a su propio cuerpo, gira y baja por la columna de al lado hacia la manzana, y se mete en un pasillo de una casilla de ancho cerrado por su cuerpo, del que no puede salir. Es la estrategia voraz que describíamos desde it04: no anticipa que el camino a la manzana lo encierra.

Acertamos las tres partes de la predicción: 14,0 manzanas (rango 13–16), un IC de anchura 3,1 y despegue antes de 50 000 pasos en todas las semillas. Doblar el presupuesto apenas mueve la meseta (13,8 en it04 con 100 000 pasos): desde los 25 000 pasos, REINFORCE solo oscila alrededor de 13–15.

**Decisión.** Es nuestro resultado de REINFORCE con el diseño final. Su `policy.pt` (semillas 0–4) es el modelo que se entrega.

---

## Iteración 8 · `it08_final_baseline`

**Hipótesis.** En it05 el baseline no subió el techo y quedó algo por debajo (12,4 frente a 13,8), pero con 2 semillas. Con la recompensa por potencial la señal ya es densa y la normalización del lote ya resta un baseline constante, así que v̂ aporta poca reducción de varianza adicional; además, el crítico ve un objetivo no markoviano (la observación no permite distinguir del todo los estados cerca del límite de hambre, aunque casi no haya muertes por hambre).

**Cambio.** it07 + `--baseline` (5 semillas, 200 000 pasos).

```
./itera.sh it08_final_baseline --obs custom --reward custom --baseline --seeds 0-4 --steps 200000
```

**Predicción.** Manzanas ≈ 12–15, en torno a 1 manzana por debajo de it07, con los IC solapados (diferencia no significativa con 5 semillas). Curvas algo más estables por semilla. Causa de fin ≈ 100 % «cuerpo».

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it07_final | REINFORCE | custom | custom | 5 | 200.098 | 13,98 | [12,33, 15,41] | 14,39 | 0 % | 100 % | 0 % |
| it08_final_baseline | REINFORCE + baseline | custom | custom | 5 | 200.322 | 13,96 | [12,50, 15,64] | 13,59 | 0 % | 100 % | 0 % |

Manzanas por semilla: 13,8 · 12,7 · 11,8 · 14,4 · 17,2. Diferencia con it07 (con − sin baseline): **−0,02 manzanas, IC 95 % bootstrap [−2,1, +2,3]**. Curvas por semilla algo más regulares que en it07: tras el despegue, la variación media entre evaluaciones consecutivas es de 0,85 manzanas (it07: 1,14), aunque dos semillas de it08 también tienen caídas puntuales de más de 2 manzanas; la semilla 4 sigue subiendo hasta 18,4 al final.

Acertamos que la diferencia no sería significativa (IC de la diferencia centrado en 0) y, en parte, que las curvas serían algo más estables (efecto pequeño); fallamos el «1 manzana por debajo» que habíamos extrapolado de it05: con 5 semillas, la diferencia de it04 frente a it05 (1,3 manzanas con 2 semillas) desaparece. Es un buen ejemplo de por qué no se concluye con 2 semillas.

**Decisión.** Con este diseño, el baseline no mejora REINFORCE en manzanas: la recompensa por potencial ya da una señal densa y la normalización del lote ya actúa como baseline constante, de modo que la reducción de varianza que aporta v̂ no se traduce en un techo más alto. El límite lo pone la estrategia voraz, que ninguna de las dos versiones supera.

---

## Iteración 9 · `it09_ref` (A2C y PPO)

**Hipótesis.** A2C y PPO de SB3 (hiperparámetros por defecto, un solo entorno, mismo diseño, presupuesto y semillas) usan un crítico con bootstrap y GAE, y actualizan mucho más a menudo que REINFORCE, que espera a terminar 8 partidas. PPO, además, reutiliza cada lote durante varias épocas con un recorte que evita pasos demasiado grandes: debería ser más eficiente en muestras y quizá aprender a sobrevivir algo más. A2C con un solo entorno y 5 pasos por actualización suele ser muy ruidoso. Un detalle: SB3 sí distingue truncated de terminated (hace bootstrap con v̂ al morir de hambre), y REINFORCE no.

**Cambio.** Algoritmo: A2C y PPO de SB3 con el diseño final (obs de 18 valores + recompensa por potencial), 5 semillas, 200 000 pasos.

```
./itera.sh it09_ref --sb3 --obs custom --reward custom --seeds 0-4 --steps 200000
```

**Predicción.** PPO ≈ 18–25 manzanas, por encima de REINFORCE, y muriendo a mayor longitud. A2C ≈ 8–15, con mucha varianza entre semillas, quizá por debajo de REINFORCE. Causa de fin dominante «cuerpo» en los dos.

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it07_final | REINFORCE | custom | custom | 5 | 200.098 | 13,98 | [12,33, 15,41] | 14,39 | 0 % | 100 % | 0 % |
| it09_ref_a2c | A2C | custom | custom | 5 | 200.000 | 20,30 | [18,87, 21,79] | 20,40 | 0 % | 100 % | 0 % |
| it09_ref_ppo | PPO | custom | custom | 5 | 200.704 | 24,51 | [21,60, 26,71] | 25,45 | 0 % | 100 % | 0 % |

Manzanas por semilla: A2C 22,3 · 18,7 · 18,0 · 21,9 · 20,5; PPO 25,3 · 27,0 · 18,9 · 27,2 · 24,0. Diferencias (IC 95 % bootstrap): PPO − REINFORCE **+10,5 [+7,3, +13,4]**; A2C − REINFORCE **+6,3 [+4,2, +8,6]**; PPO − A2C +4,2 [+1,0, +7,0]. Curvas (figura `figuras/resultados_finales.png`): PPO pasa de 17 manzanas a 25 000 pasos a 23 a 50 000 y se mantiene entre 23 y 25; A2C sube despacio pero sin parar (11 → 15 → 21 a 125 000 pasos) y luego se estabiliza en ≈ 20. Los dos mueren siempre por «cuerpo», pero mucho más largos: ≈ 27 casillas PPO y ≈ 23 A2C, frente a ≈ 17 REINFORCE.

PPO cae dentro del rango que predijimos (24,5, rango 18–25) y muere a mayor longitud, como esperábamos. **A2C nos ha sorprendido**: predijimos 8–15 y por debajo de REINFORCE, y saca 20,3, con poca varianza entre semillas (IC de anchura 2,9). Esperábamos que actualizar cada 5 pasos con un solo entorno fuera demasiado ruidoso, pero con la señal densa del shaping y una observación compacta, el crítico con bootstrap aprende bien y la actualización frecuente gana. Las diferencias con REINFORCE son claras (IC lejos de 0).

**Decisión.** Con el mismo diseño, presupuesto y semillas, los métodos actor-crítico con bootstrap rompen el techo de ≈ 17 casillas de REINFORCE. Los rasgos que en it03 e it06 no servían a REINFORCE («espacio», información del cuerpo) probablemente los aprovechan PPO y A2C: el crítico con bootstrap propaga el valor de no encerrarse varios pasos hacia atrás sin esperar al final de la partida. Lo comentamos en las conclusiones del informe.
