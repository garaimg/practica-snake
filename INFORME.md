# Mejorar un agente de REINFORCE en el Snake

## Integrantes del grupo: Xabat Maortua, Garai Martínez de Santos, Mikel Hernández y Markel Crespo <br> 
· Máster en Computación y Sistemas Inteligentes · Universidad de Deusto

Todos los números salen de `tabla_diario.md`, y cada iteración está explicada paso a paso en `DIARIO.md`. Medimos el rendimiento en **manzanas por partida**: para cada semilla, la media de las 3 últimas evaluaciones (20 partidas cada una, eligiendo siempre la acción más probable), y después la media entre semillas. El intervalo de confianza (IC 95 %) se calcula por *bootstrap* sobre las semillas.

## 1. Implementación (TODO 1–5) y decisiones

- **Red de política.** Una red pequeña (entrada → 64 → 64 → 4 neuronas, activación tanh) que da una puntuación por cada una de las 4 acciones. `Categorical` convierte esas puntuaciones en probabilidades. Al empezar, las puntuaciones son parecidas, así que el agente elige casi al azar y explora.
- **reward_to_go.** Para cada paso calcula lo que el agente ganará desde ahí hasta el final (Gₜ), recorriendo la partida hacia atrás: Gₜ = Rₜ₊₁ + γGₜ₊₁. Lo comprobamos con el ejercicio de la U1 (G₀ = 8,1).
- **collect_episode.** Juega una partida eligiendo las acciones con la red y guarda la probabilidad (en logaritmo) de cada acción. La guarda sin desconectarla de la red, porque la necesitamos para calcular el gradiente. La partida acaba al chocar (`terminated`) o al pasar demasiado tiempo sin comer (`truncated`).
- **Pérdida.** pérdida = −media(log π(Aₜ|Sₜ) · Gₜ). Al minimizarla, las acciones que llevaron a buenos resultados se vuelven más probables, y las que llevaron a malos, menos. `--check` comprueba que el signo es el correcto.
- **Normalización.** Antes de usar los Gₜ de un lote les restamos la media y los dividimos por la desviación. Restar la media hace que las acciones «peores que la media del lote» se castiguen y las «mejores» se premien, lo que reduce el ruido del aprendizaje. Dividir hace que el tamaño del paso no dependa de la recompensa que usemos, así que no hay que reajustar `lr` al cambiarla. Con baseline normalizamos la ventaja (ver abajo) en vez de G.
- **Tamaño del lote.** 8 partidas por actualización (el valor por defecto). Más partidas dan un gradiente menos ruidoso, pero menos actualizaciones con los mismos pasos. No lo cambiamos porque el ruido no era el problema: desde it04 el agente aprende en menos de 25 000 pasos (§3).
- **Baseline.** Una segunda red, el *crítico* v̂(s), aprende cuántas manzanas se suelen conseguir desde cada estado. Entonces se compara cada resultado con lo esperado: ventaja Âₜ = Gₜ − v̂(Sₜ). Si salió mejor de lo esperado, la acción se refuerza; si salió peor, se debilita. Usamos `detach()` para que la pérdida de la política no modifique al crítico (`--check` lo verifica). El crítico se entrena aparte, con su propio optimizador (`--lr-value` 1e-3).
- **Chocar frente a morir de hambre.** Chocar (`terminated`) es un final de verdad. Morir de hambre (`truncated`, 144 pasos sin comer) es un corte artificial para que la partida no dure para siempre. REINFORCE espera al final de la partida para calcular lo que ganó, así que trata los dos casos igual: en un corte por hambre cree que los últimos pasos no valían nada. Para el crítico es más delicado, porque tiene que predecir ese corte. Con la observación original no podría, porque no ve cuánto lleva sin comer; con la nuestra sí, porque incluye el rasgo «hambre». En la práctica da igual: con el diseño final ninguna partida acaba por hambre. A2C y PPO sí distinguen los dos casos.
- **Validación.** `--check` correcto en TODO 1–7. En CartPole (50 000 pasos) llega al máximo, 500, a los 30 000 pasos sin baseline, y a 482 con baseline. En el Snake, la política aleatoria come 0,02 manzanas por partida, la observación original 0,17 (it01) y el diseño final 14,0 (it07).

## 2. Diseño del problema (TODO 6 y 7)

- **Observación: qué ve el agente.** 18 números entre 0 y 1, todos medidos desde la cabeza. Las direcciones van en el mismo orden que las acciones (izquierda, derecha, abajo, arriba), así cada dato queda «alineado» con la acción que lleva hacia allí:
    - **peligro** (4): si la casilla de al lado es pared o cuerpo. No cuenta la punta de la cola, que se mueve en ese mismo paso.
    - **manzana** (4): si la manzana está a la izquierda, derecha, abajo o arriba.
    - **dirección** (4): hacia dónde se mueve ahora.
    - **espacio** (4): cuántas casillas libres hay en línea recta en cada dirección. Es un dato calculado y lo declaramos, como piden las reglas.
    - **longitud** (1) y **hambre** (1): lo larga que es la serpiente y cuánto lleva sin comer.

    Solo describe el estado: no busca caminos ni recomienda acciones.

    *Por qué medido desde la cabeza:* lo que importa para decidir es qué hay al lado de la cabeza, no en qué casilla del tablero está. Con coordenadas absolutas, la red tendría que aprender dónde está cada pared y no podría ver su cuerpo. Con nuestros datos, la regla es casi directa: «si hay peligro a la derecha, no vayas a la derecha; si la manzana está arriba, ve arriba». it01 frente a it02 lo confirma: cambiando solo la observación pasa de 0,17 a 10,7 manzanas.

- **Recompensa: qué se premia.** +1 al comer y −1 al morir («sparse»), más una pequeña ayuda por acercarse a la manzana. La ayuda se calcula con una función de *potencial*, Φ(s) = −distancia(cabeza, manzana)/(2n), y en cada paso se suma γΦ(s′) − Φ(s), con Φ = 0 al terminar la partida y γ = 0,99. Este tipo de ayuda tiene una ventaja demostrada (Ng, Harada y Russell, 1999): no cambia cuál es la mejor forma de jugar. Si el agente da vueltas acercándose y alejándose, lo que gana y lo que pierde se cancelan, así que no le compensa hacer trampas. La recompensa «distance» del entorno (+0,1 al acercarse, −0,1 al alejarse) no tiene esa garantía: con γ < 1, acercarse y luego alejarse da +0,1 − 0,99·0,1 > 0, y el agente podría aprovecharlo dando vueltas en lugar de comer (efecto cobra).

    *Decisión final:* nos quedamos con la recompensa por potencial (it04). Frente a «sparse» (it02), el agente empieza a comer mucho antes (en menos de 25 000 pasos en lugar de 50 000–75 000) y las dos semillas dan resultados casi iguales (anchura del IC de 13,7 a 0,9). Y suben las manzanas, no solo la recompensa: de 10,7 a 13,8.

## 3. Proceso: la cadena de iteraciones

Fase de exploración: 2 semillas y 100 000 pasos por iteración. Cada iteración cambia una sola cosa respecto a la que toma como referencia. La confirmación con 5 semillas (it07–it09) está en §4.

| Iteración | Cambio (respecto a) | Manzanas | IC 95 % | Pared / Cuerpo / Hambre | Decisión |
|---|---|---|---|---|---|
| it01_original | punto de partida (obs. original, sparse) | 0,17 | [0,08, 0,25] | 100 / 0 / 0 % | No ve lo necesario → obs. propia |
| it02_custom | observación propia (it01) | 10,67 | [3,83, 17,50] | 3 / 78 / 19 % | Se queda |
| it03_sin_espacio | quitar «espacio» (it02) | 11,66 | [8,72, 14,60] | 0 / 100 / 0 % | Diferencia dentro del ruido: se mantiene «espacio» |
| it04_reward_custom | recompensa por potencial (it02) | 13,77 | [13,33, 14,20] | 0 / 100 / 0 % | Se queda: diseño final |
| it05_baseline | + baseline (it04) | 12,44 | [12,22, 12,67] | 0 / 100 / 0 % | No mejora; se confirma en it08 |
| it06_cola | + dato «cola» (it04) | 12,28 | [11,32, 13,23] | 1 / 99 / 0 % | Se descarta |

![Exploración: manzanas por partida, media de 2 semillas](figuras/exploracion.png)

**it01** (observación original): solo aprende a no ir hacia atrás. Las muertes contra su propio cuello pasan del 98 % al 0 %, pero ahora el 100 % de las partidas acaba contra la pared, y no persigue la manzana (solo el 46 % de sus pasos se acercan, como al azar). Conclusión: el problema es lo que ve.

**it02** (observación propia): 10,7 manzanas. Ya casi no choca con la pared; ahora muere sobre todo contra su cuerpo (78 %). Las dos semillas son muy distintas: una tarda 75 000 pasos en empezar a comer.

**it03** (quitamos «espacio», el único dato que ve el cuerpo a distancia): no empeora (11,7, una diferencia dentro del ruido). El agente aún no usa ese dato: va derecho a la manzana (más del 90 % de sus pasos se acercan) y muere al medir unas 18 casillas. Lo mantuvimos, como habíamos dicho antes de lanzar que haríamos si la diferencia era tan pequeña.

**it04** (recompensa por potencial): las dos semillas empiezan a comer antes de 25 000 pasos (13–15 manzanas) y terminan en 13,8 con un IC estrecho. Pero la curva se queda plana: el agente llega al límite de su estrategia «ir siempre derecho a la manzana», que acaba encerrándolo.

**it05** (baseline): mismo límite, curva más estable, algo por debajo (12,4).

**it06** (añadir dónde está la cola, para evitar encerrarse): muere a la misma longitud (unas 17–18 casillas) y tarda más en empezar a comer, porque tiene 4 datos más que no le sirven para comer. Se descarta.

**Lo que aprendimos de it03 e it06:** darle más información sobre su cuerpo no ayuda a REINFORCE. Esa información solo importa cuando la serpiente ya es larga, al final de las partidas, y el agente no tiene motivo para aprender a usarla.

**Diseño final:** observación de 18 datos + recompensa por potencial.

## 4. Resultados (5 semillas, 200 000 pasos)

| Iteración | Algoritmo | Manzanas | IC 95 % | IQM | Por semilla | Pared / Cuerpo / Hambre |
|---|---|---|---|---|---|---|
| it07_final | REINFORCE | 13,98 | [12,33, 15,41] | 14,39 | 15,4 · 14,4 · 10,9 · 13,4 · 15,8 | 0 / 100 / 0 % |
| it08_final_baseline | REINFORCE + baseline | 13,96 | [12,50, 15,64] | 13,59 | 13,8 · 12,7 · 11,8 · 14,4 · 17,2 | 0 / 100 / 0 % |
| it09_ref_a2c | A2C (SB3) | 20,30 | [18,87, 21,79] | 20,40 | 22,3 · 18,7 · 18,0 · 21,9 · 20,5 | 0 / 100 / 0 % |
| it09_ref_ppo | PPO (SB3) | 24,51 | [21,60, 26,71] | 25,45 | 25,3 · 27,0 · 18,9 · 27,2 · 24,0 | 0 / 100 / 0 % |

Los cuatro usan el mismo diseño (observación de 18 datos + recompensa por potencial), las semillas 0–4 y un solo entorno. A2C y PPO usan la configuración por defecto de SB3. IQM es la media sin el 25 % de valores más altos ni el 25 % más bajos. Como referencia, la política aleatoria come 0,02 manzanas.

![Manzanas por partida en evaluación: media entre 5 semillas e IC 95 %](figuras/resultados_finales.png)

## 5. Conclusiones y límites del diseño

- **REINFORCE con y sin baseline.** La diferencia es de −0,02 manzanas, con un IC 95 % de [−2,1, +2,3]: el baseline no mejora nada. Las curvas salen algo más suaves (de una evaluación a la siguiente cambian 0,85 manzanas de media, frente a 1,14 sin baseline), pero el límite es el mismo. Hay dos motivos. Primero, el ruido ya estaba controlado: la recompensa por potencial da información en cada paso y la normalización ya resta la media. Segundo, el límite no lo pone el ruido, sino la estrategia de ir derecho a la manzana. Con 2 semillas (it05) parecía que el baseline empeoraba 1,3 manzanas; con 5, esa diferencia desapareció. Por eso no se debe concluir nada con solo 2 semillas.
- **Frente a A2C y PPO.** Con el mismo diseño y el mismo número de pasos, PPO come 10,5 manzanas más que REINFORCE [+7,3, +13,4] y A2C 6,3 más [+4,2, +8,6]. PPO también supera a A2C por 4,2 [+1,0, +7,0]. Los tres mueren siempre contra su cuerpo, pero A2C y PPO lo hacen mucho más largos (unas 23 y 27 casillas, frente a 17). La diferencia está en cuándo aprenden. REINFORCE espera a terminar 8 partidas para saber si una acción fue buena. A2C y PPO usan el crítico para estimar el valor de un estado sin esperar al final (*bootstrap*) y aprenden mucho más a menudo. Así pueden aprender pronto que meterse en un hueco cerrado es malo, aunque la muerte llegue muchos pasos después. Eso es justo lo que REINFORCE no consigue. A2C nos sorprendió: esperábamos que fuera muy ruidoso con un solo entorno, pero la recompensa por potencial lo estabiliza.
- **Límites del diseño.** El agente ve su cuerpo solo en la casilla de al lado (peligro) y en línea recta (espacio). No puede saber que un giro lo lleva a una zona cerrada por su propio cuerpo, que es la única causa de muerte en todas las configuraciones finales. Saberlo con seguridad exigiría buscar todas las casillas a las que puede llegar, y las reglas no permiten búsquedas en la observación. Una alternativa permitida sería darle un trozo del tablero alrededor de la cabeza (por ejemplo, 5 × 5 casillas), que describe el estado sin decidir por él. Pero it03 e it06 indican que, con REINFORCE, más información no basta: haría falta además aprender a largo plazo, como A2C y PPO, o más pasos de entrenamiento. Por último, las conclusiones de la exploración se basan en 2 semillas; solo las de §4 tienen 5.
