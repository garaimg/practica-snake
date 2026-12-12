# Mejorar un agente de REINFORCE en el Snake

## Integrantes del grupo: Xabat Maortua, Garai Martínez de Santos, Mikel Hernández y Markel Crespo <br> 
· Máster en Computación y Sistemas Inteligentes · Universidad de Deusto

Los números salen de `tabla_diario.md`; el detalle de cada iteración (hipótesis, predicción, resultado y decisión) está en `DIARIO.md`. Manzanas = media de las 3 últimas evaluaciones (20 partidas deterministas) de cada semilla, promediada entre semillas; IC 95 % por bootstrap sobre semillas.

## 1. Implementación (TODO 1–5) y decisiones

- **Red de política.** MLP obs → 64 → 64 → 4 con tanh; devuelve logits y `Categorical` aplica el softmax. Inicialización por defecto de PyTorch: con 64 entradas los logits iniciales son pequeños, así que la política de partida es casi uniforme.
- **reward_to_go.** Una pasada hacia atrás, Gₜ = Rₜ₊₁ + γGₜ₊₁. Comprobado con el ejercicio de la U1 (G₀ = 8,1).
- **collect_episode.** Muestrea de πθ y guarda log π(Aₜ|Sₜ) **con** grafo (hace falta para ∇θ); la partida acaba con `terminated` o `truncated`.
- **Pérdida.** loss = −mean(log π(Aₜ|Sₜ) · Ψₜ) sobre todos los pasos del lote; su gradiente es −∇J estimado. `--check` comprueba el signo: con retornos positivos un paso aumenta la probabilidad de las acciones tomadas.
- **Normalización.** Sin baseline se normaliza G en el lote (media 0, desviación 1). Restar la media es un baseline constante (reduce varianza sin sesgo) y dividir por la desviación fija la escala del paso, de modo que `lr` no depende de la recompensa elegida (sparse o shaping). Con baseline se normaliza la ventaja Â, no G: el crítico aprende G sin normalizar (un objetivo estable entre lotes) y la ventaja conserva el signo que aporta v̂.
- **Tamaño del lote.** 8 partidas por actualización (valor por defecto, no lo cambiamos): más partidas dan menos varianza pero menos actualizaciones con el mismo presupuesto. Como el agente despega en < 25 000 pasos desde it04 y la varianza entre semillas no era el problema (§3), no fue la variable a atacar.
- **Baseline.** Âₜ = Gₜ − v̂(Sₜ) con `detach()`: la pérdida del actor no entrena al crítico (`--check` lo verifica); v̂ (MLP 64-64, salida escalar) minimiza el ECM con Gₜ con su propio Adam (`--lr-value` 1e-3).
- **terminated vs truncated.** Chocar (terminated) es un final real del MDP; morir de hambre (truncated, 144 pasos sin comer) es un corte artificial. REINFORCE usa retornos Monte Carlo sin bootstrap, así que corta el retorno igual en los dos casos: en un corte por hambre, los estados finales reciben Gₜ ≈ 0 como si la partida hubiera acabado de verdad. Para el baseline importa más: v̂ debe predecir ese corte. Con la observación original no podría (no ve los pasos sin comer: objetivo no markoviano); con la nuestra sí, porque incluye el rasgo «hambre». En la práctica, en el diseño final el 0 % de las partidas acaba por hambre, así que el efecto es despreciable. SB3 (A2C/PPO) sí distingue los dos casos y hace bootstrap con v̂ al truncar.
- **Validación.** `--check` OK en TODO 1–7. CartPole (50 000 pasos): llega a 500 a los 30 000 pasos sin baseline y a 482 con baseline. En el Snake, la observación original pasa de 0,02 manzanas por partida (aleatoria) a 0,17 (it01), y el diseño final a 14,0 (it07).

## 2. Diseño del problema (TODO 6 y 7)

- **Observación** (18 valores en [0, 1], relativa a la cabeza; las direcciones en el orden de las acciones absolutas, de modo que cada rasgo direccional queda alineado con la acción que lleva a esa casilla): **peligro** (4: la casilla vecina es pared o cuerpo, sin contar la punta de la cola, que se libera en ese paso), **manzana** (4: está a la izquierda / derecha / abajo / arriba), **dirección** actual (4, one-hot), **espacio** (4: casillas libres en línea recta hasta pared o cuerpo, / (n − 1); rasgo calculado, declarado), **longitud** (1, / n²) y **hambre** (1, pasos sin comer / límite). Describe el estado: ni búsquedas ni acciones recomendadas.
  *Por qué relativa y no absoluta:* la decisión correcta depende de qué hay *al lado de la cabeza*, no de dónde está la cabeza en el tablero. Con coordenadas absolutas la red tiene que aprender umbrales sobre x e y para cada pared y no puede ver el cuerpo; con rasgos relativos y alineados con las acciones, la relación «peligro/manzana en la dirección a → acción a» es casi lineal y la generaliza a cualquier posición. it01 frente a it02 lo confirma: 0,17 → 10,7 manzanas cambiando solo la observación.
- **Recompensa.** «sparse» (+1 comer, −1 morir) + shaping basado en potencial, Φ(s) = −distancia Manhattan(cabeza, manzana)/(2n), F = γΦ(s′) − Φ(s), con Φ = 0 en estados terminales y γ = 0,99, el mismo que el del algoritmo. Por Ng, Harada y Russell (1999) no cambia la política óptima. La suma descontada de F a lo largo de un ciclo telescopa a 0, así que no se gana nada dando vueltas. El «distance» del entorno (+0,1 al acercarse / −0,1 al alejarse) no es de potencial: sin descontar un bucle también suma 0, pero con γ < 1 acercarse y luego alejarse da +0,1 − 0,99·0,1 > 0, y se puede explotar (efecto cobra).
  *Decisión final:* nos quedamos con la recompensa por potencial (it04). Frente a «sparse» (it02) adelanta el despegue de 50 000–75 000 a < 25 000 pasos y reduce la varianza entre semillas (IC de anchura 13,7 → 0,9 con 2 semillas). Cuando cambia, las manzanas suben, no solo el retorno (10,7 → 13,8).

## 3. Proceso: la cadena de iteraciones

Exploración (2 semillas, 100 000 pasos). Cada iteración cambia una sola cosa respecto a su referencia; las de confirmación (it07–it09, 5 semillas) están en §4.

| Iteración | Cambio (respecto a) | Manzanas | IC 95 % | Pared / Cuerpo / Hambre | Decisión |
|---|---|---|---|---|---|
| it01_original | punto de partida (obs. original, sparse) | 0,17 | [0,08, 0,25] | 100 / 0 / 0 % | El límite es lo que ve → obs. propia |
| it02_custom | observación propia (it01) | 10,67 | [3,83, 17,50] | 3 / 78 / 19 % | Se queda |
| it03_sin_espacio | ablación: sin «espacio» (it02) | 11,66 | [8,72, 14,60] | 0 / 100 / 0 % | Dentro del ruido: se mantiene «espacio» |
| it04_reward_custom | recompensa por potencial (it02) | 13,77 | [13,33, 14,20] | 0 / 100 / 0 % | Se queda: diseño final |
| it05_baseline | + baseline (it04) | 12,44 | [12,22, 12,67] | 0 / 100 / 0 % | No sube el techo; se confirma en it08 |
| it06_cola | + rasgo «cola» (it04) | 12,28 | [11,32, 13,23] | 1 / 99 / 0 % | Se descarta |

![Exploración: manzanas por partida, media de 2 semillas](figuras/exploracion.png)

**it01** (observación original): solo aprende a no girar hacia atrás (de 98 % de muertes por «cuerpo» a 0 %) y muere el 100 % contra la pared; no sigue la manzana (46 % de pasos la acercan, como al azar) → el límite es lo que ve. **it02** (observación propia): 10,7 manzanas, y la causa de fin pasa a ser «cuerpo» (78 %), aunque con mucha varianza entre semillas (una tarda 75 000 pasos en despegar). **it03** (ablación de «espacio», el único rasgo que ve el cuerpo a distancia): no empeora (11,7; dentro del ruido); con 100 000 pasos el agente no lo usa, va derecho a la manzana (> 90 % de pasos la acercan) y muere al medir ≈ 18. Lo mantuvimos, como habíamos dicho en la predicción que haríamos si la diferencia quedaba dentro del ruido. **it04** (recompensa por potencial): despega en < 25 000 pasos en las dos semillas (13–15 manzanas) y termina en 13,8 con un IC estrecho, pero se aplana: alcanza el techo de la estrategia voraz. **it05** (baseline): mismo techo, curva más estable, algo por debajo (12,4). **it06** (añadir la posición de la cola, para atacar las muertes por «cuerpo»): no cambia la longitud al morir (≈ 17–18) y retrasa el despegue (4 entradas más que no sirven para comer); se descarta. Lección de it03 e it06: añadir información sobre el cuerpo no ayuda a REINFORCE, porque solo importa en las partidas largas, cerca del final, y el agente no tiene incentivo para usarla. Diseño final: observación de 18 valores + recompensa por potencial.

## 4. Resultados (5 semillas, 200 000 pasos)

| Iteración | Algoritmo | Manzanas | IC 95 % | IQM | Por semilla | Pared / Cuerpo / Hambre |
|---|---|---|---|---|---|---|
| it07_final | REINFORCE | 13,98 | [12,33, 15,41] | 14,39 | 15,4 · 14,4 · 10,9 · 13,4 · 15,8 | 0 / 100 / 0 % |
| it08_final_baseline | REINFORCE + baseline | 13,96 | [12,50, 15,64] | 13,59 | 13,8 · 12,7 · 11,8 · 14,4 · 17,2 | 0 / 100 / 0 % |
| it09_ref_a2c | A2C (SB3) | 20,30 | [18,87, 21,79] | 20,40 | 22,3 · 18,7 · 18,0 · 21,9 · 20,5 | 0 / 100 / 0 % |
| it09_ref_ppo | PPO (SB3) | 24,51 | [21,60, 26,71] | 25,45 | 25,3 · 27,0 · 18,9 · 27,2 · 24,0 | 0 / 100 / 0 % |

Mismo diseño (observación de 18 valores + recompensa por potencial), semillas 0–4, un solo entorno; A2C y PPO con los hiperparámetros por defecto de SB3. Política aleatoria: 0,02 manzanas.

![Manzanas por partida en evaluación: media entre 5 semillas e IC 95 %](figuras/resultados_finales.png)

## 5. Conclusiones y límites del diseño

- **REINFORCE con y sin baseline.** La diferencia es −0,02 manzanas, IC 95 % [−2,1, +2,3]: con este diseño no hay mejora. El baseline suaviza un poco las curvas por semilla (variación media entre evaluaciones consecutivas de 0,85 manzanas frente a 1,14 sin baseline), pero no sube el techo. El motivo: la recompensa por potencial ya da una señal densa y la normalización del lote ya actúa como baseline constante, así que la reducción de varianza adicional de v̂ es pequeña. Y el techo no lo pone la varianza, sino la estrategia voraz. La diferencia de it05 frente a it04 con 2 semillas (−1,3) desapareció con 5: no se concluye con 2 semillas.
- **Frente a A2C y PPO.** Con el mismo diseño y presupuesto, PPO saca +10,5 manzanas [+7,3, +13,4] más que REINFORCE y A2C +6,3 [+4,2, +8,6]; PPO supera a A2C por +4,2 [+1,0, +7,0]. Los dos mueren igualmente por «cuerpo», pero mucho más largos (≈ 27 y ≈ 23 casillas, frente a ≈ 17). Los actor-crítico hacen bootstrap con un crítico y actualizan cada pocos pasos (A2C cada 5, PPO cada 2048 con 10 épocas por lote), en lugar de esperar a 8 partidas completas: propagan hacia atrás el valor de no encerrarse sin esperar al final de la partida, que es justo el crédito a largo plazo que REINFORCE no consigue asignar. A2C nos sorprendió: predijimos que sería muy ruidoso con un solo entorno, pero la señal densa del shaping lo estabiliza.
- **Límites del diseño.** La observación ve el cuerpo solo a un paso (peligro) y en línea recta (espacio): no puede anticipar que un giro lleva a una zona cerrada por el propio cuerpo, que es la única causa de fin en todas las configuraciones finales. Saberlo con exactitud exigiría una búsqueda (un *flood fill* del área alcanzable), que las reglas no permiten en la observación. Una alternativa permitida sería una ventana local de ocupación alrededor de la cabeza (p. ej. 5 × 5), que describe el estado sin decidir. Pero it03 e it06 sugieren que, con REINFORCE, más información sobre el cuerpo no basta: haría falta además mejor asignación de crédito (bootstrap, como A2C/PPO) o más presupuesto. Por último, las conclusiones de exploración se basan en 2 semillas; solo las de §4 tienen 5.
