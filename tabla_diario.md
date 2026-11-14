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
