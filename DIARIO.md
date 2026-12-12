# Diario de iteraciones · REINFORCE en el Snake

## Integrantes del grupo: Xabat Maortua, Garai Martínez de Santos, Mikel Hernández y Markel Crespo <br> 
Uso de asistentes de IA (para qué y en qué partes):
- Claude Code (Anthropic): script `itera.sh` y plantillas de `DIARIO.md` e `INFORME.md` y ayuda en el desarrollo del código.

## Reglas

- Cada iteración cambia **una sola cosa** respecto a otra anterior: la observación, la recompensa, un hiperparámetro, el baseline…
- La hipótesis, el cambio y la predicción se escriben **antes de lanzar**. El resultado y la decisión, después.
- Cada iteración se lanza con `./itera.sh itNN_nombre <argumentos>`. El script guarda la ficha en git **antes** de entrenar (así queda probado que la predicción es previa), entrena, genera `tabla_diario.md` y guarda los logs. Al terminar: `./itera.sh --cerrar itNN_nombre`.
- **Explorar barato**: 2 semillas y 100 000 pasos. **Confirmar caro**: solo las configuraciones finales, con 5 semillas y 200 000 pasos.
- Una iteración que no mejora, bien analizada, vale lo mismo que una que mejora.

Iteraciones obligatorias: (1) observación original; (2) al menos una observación propia; (3) quitar un dato de la observación para ver cuánto aporta (ablación); (4) con y sin baseline (5 semillas); (5) A2C y PPO con el diseño final (5 semillas).

## Comprobaciones previas

- **Política aleatoria** (`python snake_env.py`, 50 partidas): 0,02 manzanas por partida y 4,4 pasos de media. El 98 % de las partidas acaba contra su propio cuerpo (49 de 50), porque 1 de cada 4 acciones es ir hacia atrás y chocar con el cuello. Es el mínimo a superar.
- **`--check`**: TODO 1–5 correctos (valores de `reward_to_go`, tamaños, signo de la pérdida, el actor no entrena al crítico). TODO 6 y 7: observación de 18 valores entre 0 y 1 y recompensa siempre finita.
- **CartPole** (`--env CartPole-v1 --seeds 0 --steps 50000`): sin baseline, el retorno sube 9 → 110 → 409 → **500** (a los 30 000 pasos) → 377; con baseline, 9 → 147 → 462 → 478 → 482 → 371. Los dos aprenden (el máximo es 500). La bajada final es normal en REINFORCE con un `lr` fijo. Conclusión: el algoritmo funciona, así que si algo no aprende en el Snake será por el diseño.
- **Recompensa propia**: dando tres vueltas a un cuadrado de 2×2 (12 pasos) la ayuda suma +0,035, prácticamente 0. Es decir, dar vueltas no da puntos. Con la recompensa «distance» del entorno no pasa lo mismo: acercarse (+0,1) y luego alejarse (−0,99·0,1) deja un pequeño beneficio, y el agente podría aprovecharlo dando vueltas.

## Plan (reescrito con las iteraciones que se hicieron)

| # | Tag | Cambio respecto a | Para qué |
|---|---|---|---|
| 1 | `it01_original` | — | Punto de partida obligatorio |
| 2 | `it02_custom` | it01: `--obs custom` | Observación relativa a la cabeza (peligro, manzana, dirección, espacio, longitud, hambre) |
| 3 | `it03_sin_espacio` | it02: quitar «espacio» | Ablación del dato calculado, el único que ve el cuerpo a distancia (it02 muere contra su cuerpo) |
| 4 | `it04_reward_custom` | it02: `--reward custom` | Ayuda por acercarse a la manzana, para que aprenda antes (en it02 una semilla tardó 75 000 pasos) |
| 5 | `it05_baseline` | it04: `--baseline` | Que el aprendizaje sea menos ruidoso |
| 6 | `it06_cola` | it04: añadir el dato «cola» | Evitar que se encierre con su cuerpo (muere así al medir unas 18 casillas) |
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

Sobre la columna «Cambia»: compara cada fila con la de arriba, no con la iteración que tomamos como referencia. Por eso algunas filas muestran dos cambios. it04 se compara con it02 (solo cambia la recompensa; tras it03 se volvió a poner «espacio»). it06 se compara con it04 (solo añade «cola»). it07 es it04 con 5 semillas y 200 000 pasos. Respecto a su referencia, cada iteración cambia una sola cosa.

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

Evolución de las manzanas: semilla 0: 0 → 0,05 → 0,05 → 0,05 → 0,15; semilla 1: 0 → 0 → 0,20 → 0,35 → 0,20. Jugando 50 partidas con el modelo final: 0,12 y 0,22 manzanas (máximo 2), unos 28 pasos por partida y el **100 %** muere contra la pared, midiendo unas 3 casillas. Nunca da vueltas sin sentido, pero solo el **46 %** de sus pasos lo acercan a la manzana, lo mismo que moverse al azar.

Acertamos cómo muere (pasa de chocar con su cuerpo a chocar con la pared), pero fallamos mucho en las manzanas (0,17 frente a 1–2). Lo único que aprende es a **no ir hacia atrás** (0 % de muertes contra su cuerpo, frente al 98 % al azar), porque la última acción está en la observación. No aprende a ir a por la manzana aunque sabe dónde está. El motivo: al principio casi nunca come (0,02 manzanas por partida), así que casi todo lo que aprende viene del −1 de morir, que no tiene nada que ver con la manzana. Y las paredes solo podría deducirlas de sus coordenadas, algo que no aprende en 100 000 pasos.

**Decisión.** El problema es lo que ve: no sabe directamente si el siguiente paso lo mata ni hacia qué lado está la manzana. Pasamos a nuestra observación (it02) y mantenemos la recompensa sparse, para cambiar solo una cosa.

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

Evolución de las manzanas: semilla 0: 0 → 1,0 → **19,05** → 16,45 → 17,00 (empieza a comer entre los 25 000 y los 50 000 pasos y luego se estanca); semilla 1: 0,05 → 0,40 → 1,00 → 1,75 → **8,75** (empieza tarde y sigue subiendo al final). Con 50 partidas del modelo final: semilla 0, 15,9 manzanas (máximo 32), el 98 % muere contra su cuerpo midiendo 19 casillas de media, y el 95 % de sus pasos lo acercan a la manzana; semilla 1, 8,3 manzanas (máximo 19), el 100 % muere contra su cuerpo midiendo 11, y el 84 % de sus pasos lo acercan.

Superamos la predicción (10,7 frente a 4–8). Pasar de 0,17 a 10,7 manzanas cambiando solo la observación confirma que el problema de it01 era lo que veía. Casi deja de chocar con la pared (3 %) y ahora muere sobre todo contra su cuerpo, como esperábamos. El 19 % de muertes por hambre de la tabla sale de evaluaciones de la semilla 1 cuando aún estaba aprendiendo; los modelos finales casi nunca mueren de hambre (2 % de partidas dando vueltas). Ojo: las dos semillas son muy distintas, el IC [3,8, 17,5] es enorme y la semilla 1 aún no había terminado de aprender.

**Decisión.** Nuestra observación se queda como base. Ahora la serpiente muere al encerrarse con su cuerpo, y el único dato que ve el cuerpo más allá de la casilla de al lado es «espacio» (casillas libres en línea recta). Además es el dato calculado que hemos declarado, así que lo más útil es probar a quitarlo (it03).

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

Evolución de las manzanas: semilla 0: 0 → 3,85 → 7,65 → 8,00 → 10,50; semilla 1: 0,15 → 2,65 → 14,70 → 14,30 → 14,80. Con 50 partidas del modelo final: 14,5 y 15,9 manzanas (máximos 33 y 29), el 100 % muere contra su cuerpo midiendo 17,5 y 18,9 casillas, el 92–94 % de sus pasos lo acercan a la manzana y nunca da vueltas sin sentido.

Fallamos la predicción: sin «espacio» no empeora, e incluso sale algo mejor (11,7 frente a 10,7), aunque la diferencia es tan pequeña que puede ser casualidad (los IC casi coinciden). Muere igual que en it02: contra su cuerpo y midiendo unas 18 casillas. O sea, **con 100 000 pasos el agente no usa «espacio» para no encerrarse**: simplemente va derecho a la manzana (más del 90 % de sus pasos se acercan), y eso le basta hasta medir unas 18 casillas, tenga o no ese dato. Además, las dos semillas empiezan a comer pronto (2,6–3,9 manzanas a los 25 000 pasos), mientras que en it02 la semilla 1 tardó mucho. Puede ser porque con 4 datos menos la red tiene menos que aprender, pero con 2 semillas no podemos distinguirlo de la suerte.

**Decisión.** Mantenemos «espacio», como dijimos antes de lanzar que haríamos si la diferencia era tan pequeña; así no decidimos a la vista del resultado con solo 2 semillas. Queda anotado que el agente todavía no usa ese dato y que encerrarse con su cuerpo no se arregla con información en línea recta (lo comentamos en los límites del informe). En la siguiente iteración volvemos a la observación de it02 (`obs_code` 92d00a7e, idéntica).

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

Evolución de las manzanas: semilla 0: 0 → **13,10** → 12,85 → 14,20 → 12,95; semilla 1: 0,05 → **15,30** → 12,50 → 14,65 → 15,45. Con 50 partidas del modelo final: 15,2 y 13,8 manzanas (máximos 28 y 31), el 100 % muere contra su cuerpo midiendo 18,2 y 16,8 casillas, y el **98–99 %** de sus pasos lo acercan a la manzana.

Acertamos el sentido del cambio, pero el efecto fue mucho mayor de lo previsto: a los 25 000 pasos las dos semillas ya comen 13–15 manzanas (predijimos más de 3; en it02 tenían 1,0 y 0,4). El resultado final (13,8) está dentro de lo previsto (12–16), por encima de it02, y las dos semillas casi coinciden (el IC pasa de ±7 a ±0,4). Sigue muriendo siempre contra su cuerpo, como esperábamos. Pero la curva **se queda plana desde los 25 000 pasos**: el agente llega enseguida al máximo de su estrategia «ir siempre derecho a la manzana» y de ahí no pasa, porque se encierra con su cuerpo al medir unas 17–18 casillas.

**Decisión.** Nos quedamos con esta recompensa: aprende mucho antes, las semillas dan casi lo mismo y no cambia cuál es la mejor forma de jugar. El problema ya no es aprender a comer, sino que su forma de jugar (ir directo a la manzana) acaba encerrándolo. Siguiente iteración obligatoria: añadir el baseline a it04.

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

Evolución de las manzanas: semilla 0: 0 → 12,30 → 12,15 → 11,20 → 13,30; semilla 1: 0,05 → 12,55 → 12,75 → 12,20 → 13,05. Con 50 partidas del modelo final: 13,5 y 13,4 manzanas (máximos 28 y 30), el 100 % muere contra su cuerpo midiendo 16,5 y 16,4 casillas, y el 98–99 % de sus pasos lo acercan a la manzana.

Acertamos a medias. El límite es el mismo: aprende igual de rápido (a los 25 000 pasos ya come 12,3–12,6) y muere igual, contra su cuerpo midiendo unas 16,5 casillas. Y la curva es más estable (entre 11,2 y 13,3, frente a 12,5–15,5 en it04; las dos semillas casi iguales). Pero queda algo por debajo de lo previsto (12,4 frente a 13–16) y de it04 (13,8). Los IC no se solapan, pero con solo 2 semillas se subestima la incertidumbre, así que lo comprobaremos con 5 semillas (it07 frente a it08). Una posible explicación: la ayuda por acercarse ya da información en cada paso y la normalización ya resta la media, así que el crítico aporta poco y, mientras aprende, mete su propio ruido.

**Decisión.** El baseline no mejora el máximo: lo que limita es la forma de jugar (ir directo a la manzana), no el ruido del aprendizaje. it04 (sin baseline) sigue siendo la mejor configuración y es la base de it06. La comparación de verdad, con 5 semillas, será it07 frente a it08.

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

Evolución de las manzanas: semilla 0: 0 → **0,55** → 8,50 → 10,95 → 14,50 (aún subiendo); semilla 1: 0 → **2,40** → 12,55 → 13,95 → 13,20. Con 50 partidas del modelo final: 14,9 y 14,1 manzanas (máximos 36 y 27), el 96–100 % muere contra su cuerpo midiendo **18,0 y 17,1** casillas (it04: 18,2 y 16,8), y el 96–98 % de sus pasos lo acercan a la manzana.

Acertamos que la diferencia sería pequeña (12,3 frente a 13,8, con IC que se solapan con los de it02–it05), pero no aparece la señal que dijimos que buscaríamos: muere midiendo lo mismo que en it04 (unas 17–18 casillas). No aprende a seguir su cola; sigue yendo derecho a la manzana. Lo que sí cambia es **cuándo empieza a comer**: a los 25 000 pasos come 0,55 y 2,40 manzanas, frente a 13–15 en it04 con la misma recompensa. Con 4 datos más, que al principio no sirven para comer, a la red le cuesta más encontrar la relación «manzana → acción». Es lo mismo que vimos en it03 al quitar «espacio» (empezaba antes con menos datos), pero al revés.

**Decisión.** Descartamos «cola» y volvemos a la observación de it04 (18 valores; `obs_code` 92d00a7e, idéntica). Lo que aprendemos de it03 e it06: con REINFORCE y estos pasos, darle más información sobre su cuerpo no le hace pasar de unas 17–18 casillas. Esa información solo sirve cuando ya es larga, en pocas partidas y al final, así que no tiene motivo para aprender a usarla. El problema es aprender las consecuencias a largo plazo, no lo que ve. **Diseño final: observación de 18 valores + recompensa por potencial (it04).** Pasamos a confirmarlo con 5 semillas y 200 000 pasos.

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

Manzanas por semilla (media de las 3 últimas evaluaciones): 15,4 · 14,4 · 10,9 · 13,4 · 15,8. A los 50 000 pasos todas las semillas ya comen entre 9,3 y 13,5 manzanas, y terminan entre 12,0 y 16,8. La semilla 2 baja de 12,8 a 10,1 a mitad de entrenamiento y solo se recupera en parte. Siempre muere contra su cuerpo, midiendo unas 17 casillas (manzanas + 3).

Viéndolo jugar (`--watch --gif`, semilla 0, `figuras/it07_seed0.gif`: 19 manzanas, 184 pasos): va a la manzana por el camino más corto en forma de L, sin rodeos ni bucles. Al final sube pegado a su propio cuerpo, gira y baja por la columna de al lado hacia la manzana, y se mete en un pasillo de una casilla de ancho cerrado por su cuerpo, del que no puede salir. Es la estrategia voraz que describíamos desde it04: no anticipa que el camino a la manzana lo encierra.

Acertamos las tres partes de la predicción: 14,0 manzanas (previsto 13–16), un IC de anchura 3,1 y todas las semillas comiendo antes de 50 000 pasos. Doblar los pasos apenas cambia el resultado (13,8 en it04 con 100 000 pasos): desde los 25 000 pasos, REINFORCE solo oscila entre 13 y 15 manzanas.

**Decisión.** Es nuestro resultado final de REINFORCE. Sus modelos (`policy.pt`, semillas 0–4) son los que entregamos.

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

Manzanas por semilla: 13,8 · 12,7 · 11,8 · 14,4 · 17,2. Diferencia con it07 (con baseline − sin baseline): **−0,02 manzanas, IC 95 % [−2,1, +2,3]**. Las curvas de cada semilla son algo más regulares que en it07: de una evaluación a la siguiente cambian 0,85 manzanas de media (it07: 1,14), aunque dos semillas de it08 también tienen bajadas puntuales de más de 2 manzanas. La semilla 4 sigue subiendo hasta 18,4 al final.

Acertamos que no habría una diferencia clara (el IC de la diferencia incluye el 0) y, en parte, que las curvas serían algo más estables (es un efecto pequeño). Fallamos el «1 manzana por debajo» que habíamos sacado de it05: con 5 semillas, la diferencia de 1,3 manzanas que vimos con 2 semillas desaparece. Es un buen ejemplo de por qué no se debe concluir nada con solo 2 semillas.

**Decisión.** Con este diseño, el baseline no hace que REINFORCE coma más manzanas. La ayuda por acercarse ya da información en cada paso y la normalización ya resta la media, así que el crítico apenas reduce el ruido, y eso no sube el máximo. Lo que limita es la forma de jugar (ir directo a la manzana), y ninguna de las dos versiones la supera.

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

Manzanas por semilla: A2C 22,3 · 18,7 · 18,0 · 21,9 · 20,5; PPO 25,3 · 27,0 · 18,9 · 27,2 · 24,0. Diferencias (IC 95 %): PPO − REINFORCE **+10,5 [+7,3, +13,4]**; A2C − REINFORCE **+6,3 [+4,2, +8,6]**; PPO − A2C +4,2 [+1,0, +7,0]. En la figura `figuras/resultados_finales.png`, PPO pasa de 17 manzanas a los 25 000 pasos a 23 a los 50 000, y se mantiene entre 23 y 25. A2C sube despacio pero sin parar (11 → 15 → 21 a los 125 000 pasos) y luego se queda en unas 20. Los dos mueren siempre contra su cuerpo, pero mucho más largos: unas 27 casillas PPO y 23 A2C, frente a 17 REINFORCE.

PPO queda dentro de lo previsto (24,5, previsto 18–25) y muere más largo, como esperábamos. **A2C nos sorprendió**: predijimos 8–15 y por debajo de REINFORCE, y saca 20,3, con semillas muy parecidas (IC de anchura 2,9). Pensábamos que aprender cada 5 pasos con un solo entorno sería demasiado ruidoso, pero con la ayuda por acercarse y una observación pequeña, el crítico aprende bien y aprender a menudo sale ganando. Las diferencias con REINFORCE son claras (los IC están lejos del 0).

**Decisión.** Con el mismo diseño, pasos y semillas, A2C y PPO superan el límite de unas 17 casillas de REINFORCE. Probablemente aprovechan los datos que a REINFORCE no le servían en it03 e it06 («espacio» e información del cuerpo): su crítico puede aprender que meterse en un hueco cerrado es malo sin esperar al final de la partida. Lo comentamos en las conclusiones del informe.
