# Mejorar un agente de REINFORCE en el Snake

## Integrantes del grupo: Xabat Maortua, Garai Martínez de Santos, Mikel Hernández y Markel Crespo <br> 
· Máster en Computación y Sistemas Inteligentes · Universidad de Deusto
(Máximo 4 páginas. Exportad a PDF como `INFORME.pdf`; los números salen de `tabla_diario.md`.)

## 1. Implementación (TODO 1–5) y decisiones

- **Red de política.** MLP obs → 64 → 64 → 4, tanh, devuelve logits. Capa de salida con inicialización ortogonal de ganancia 0,01: la política inicial es casi uniforme (máxima entropía), así no nace sesgada hacia una dirección que la haría chocar siempre igual.
- **reward_to_go.** Una pasada hacia atrás, Gₜ = Rₜ₊₁ + γGₜ₊₁. Comprobado con el ejercicio de la U1 (G₀ = 8,1).
- **Pérdida.** loss = −mean(log π(Aₜ|Sₜ) · Ψₜ) sobre todos los pasos del lote; su gradiente es −∇J estimado.
- **Normalización.** Sin baseline se normaliza G en el lote (media 0, desviación 1). Restar la media es un baseline constante (reduce varianza sin sesgo) y dividir por la desviación fija la escala del paso, de modo que `lr` no depende de la recompensa elegida (sparse, shaping…). Con baseline se normaliza la ventaja Â, no G: el crítico aprende G sin normalizar (objetivo estable entre lotes) y la ventaja conserva el signo que aporta v̂.
- **Tamaño del lote.** 8 partidas por actualización: (justificad con datos si lo cambiáis: más partidas → menos varianza pero menos actualizaciones con el mismo presupuesto).
- **Baseline.** Âₜ = Gₜ − v̂(Sₜ) con `detach()`: la pérdida del actor no entrena al crítico; el crítico minimiza el ECM con su propio optimizador (`--lr-value`).
- **terminated vs truncated.** Chocar (terminated) es un final real del MDP; morir de hambre (truncated) es un corte artificial. REINFORCE usa retornos Monte Carlo y no hace bootstrap, así que corta el retorno igual en ambos casos. Para el baseline sí importa: v̂ aprende que los estados cercanos al límite de hambre valen poco aunque el estado (sin el rasgo «hambre» en la observación) no permita distinguirlos → el crítico ve un objetivo no markoviano. (Completad con lo que observéis.)
- **Validación.** `--check` OK y aprende en el Snake: de 0,02 manzanas por partida (aleatoria) a … (it01, observación original).

## 2. Diseño del problema (TODO 6 y 7)

- **Observación** (18 valores en [0, 1], relativa a la cabeza): peligro inmediato en las 4 direcciones, posición relativa de la manzana, dirección actual, casillas libres en línea recta (rasgo calculado, declarado), longitud y hambre. Por qué relativa y no coordenadas absolutas: …
- **Recompensa.** sparse / shaping por potencial Φ = −distancia/(2n), F = γΦ(s′) − Φ(s) (Ng et al., 1999: no cambia la política óptima; un bucle de acercarse-alejarse suma ≈ 0, evitando el efecto cobra del shaping «+0,1/−0,1»). Decisión final y por qué: …

## 3. Proceso: la cadena de iteraciones

(Resumen de la cadena del diario en 6–10 líneas: qué limitaba al agente en cada momento según las causas de fin y el `--watch`, qué se cambió y qué se aprendió, incluidas las que no mejoraron.)

## 4. Resultados (5 semillas, 200 000 pasos)

(Tabla de `diario.py` con it07, it08 e it09 + figura de `plot_results.py --metric score`.)

```
python plot_results.py logs/lab_3_3 --metric score --configs it07_final,it08_final_baseline,it09_ref_a2c,it09_ref_ppo
```

## 5. Conclusiones y límites del diseño

- REINFORCE con y sin baseline: diferencia, IC 95 % y por qué.
- Frente a A2C y PPO: …
- Límites: la observación solo ve un paso (y líneas rectas): no anticipa encerrarse con su propio cuerpo cuando la serpiente es larga → …
