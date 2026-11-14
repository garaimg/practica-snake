"""Diseño del problema del Snake: observación y recompensa  (parte de la entrega).

Aquí decidís QUÉ ve el agente y QUÉ se le premia. El mismo diseño lo usan vuestro
REINFORCE (lab_3_3_reinforce.py) y las referencias de SB3 (lab_3_3_referencia_sb3.py),
así que la comparación entre algoritmos es justa.

    TODO 6  SnakeObservation   una observación mejor que la "original"
    TODO 7  SnakeReward        una recompensa propia (si decidís cambiarla)

Regla: la observación DESCRIBE el estado; no puede contener acciones recomendadas ni el
resultado de una búsqueda (BFS, A*, una heurística que decida). Los rasgos calculados,
como las casillas libres en cada dirección, se permiten si se declaran en el diario.
Cada cambio de diseño es una iteración del diario (lanzadla con su propio --tag).

Uso desde los scripts:   --obs original|custom   --reward sparse|distance|custom

Para medir el rendimiento NO se usa el retorno (depende de la recompensa que elijáis),
sino el número de manzanas por partida (info["score"]): así se pueden comparar diseños.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import snake_env  # noqa: F401  (registra DeustoSnake-v0)
from snake_env import ENV_ID, MOVES


# =========================================================================== TODO 6
class SnakeObservation(gym.ObservationWrapper):
    """Observación diseñada por vosotros.

    Tenéis acceso al estado completo en self.env.unwrapped:
        snake (lista de (x, y), cabeza primero) · apple (x, y) · direction (0–3)
        grid_size · steps_since_apple
    y a la tabla MOVES (acción -> desplazamiento).

    Preguntas para guiar el diseño (justificadlas en el informe):
      - ¿Necesita el agente coordenadas absolutas o le basta información relativa a la cabeza?
      - ¿Cómo sabe si el siguiente paso en cada dirección es mortal?
      - ¿Qué tamaño de observación es razonable para una red pequeña?

    Regla: describe el estado, no recomiendes acciones (ver la cabecera del fichero).

    Todo es relativo a la cabeza y está en [0, 1]. Las cuatro direcciones siguen el orden
    de las acciones absolutas (MOVES: izquierda, derecha, abajo, arriba), así cada rasgo
    direccional queda alineado con la acción que lleva a esa casilla.

        peligro    (4)  1 si la casilla vecina en esa dirección es pared o cuerpo (mortal)
        manzana    (4)  1 si la manzana está a la izquierda / derecha / abajo / arriba
        direccion  (4)  dirección actual en one-hot (la contraria a ella es mortal: el cuello)
        espacio    (4)  casillas libres en línea recta hasta pared o cuerpo, / (n − 1)  [calculado]
        longitud   (1)  longitud de la serpiente / n²
        hambre     (1)  pasos desde la última manzana / límite de hambre
        cola       (4)  1 si la punta de la cola está a la izquierda / derecha / abajo / arriba  [it06]

    Ablación (diario): quitar un nombre de FEATURES cambia la observación y su tamaño.
    """

    FEATURES = ("peligro", "manzana", "direccion", "espacio", "longitud", "hambre", "cola")
    SIZES = {"peligro": 4, "manzana": 4, "direccion": 4, "espacio": 4, "longitud": 1, "hambre": 1,
             "cola": 4}

    def __init__(self, env: gym.Env):
        super().__init__(env)
        dim = sum(self.SIZES[f] for f in self.FEATURES)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(dim,), dtype=np.float32)

    def observation(self, obs: np.ndarray) -> np.ndarray:
        u = self.env.unwrapped
        n = u.grid_size
        hx, hy = u.snake[0]
        ax, ay = u.apple
        # Casillas que matan al entrar: el cuerpo salvo la punta de la cola, que avanza en
        # ese mismo paso (el entorno hace pop() de la cola antes de comprobar el choque).
        body = set(u.snake[:-1])

        def blocked(x, y):
            return not (0 <= x < n and 0 <= y < n) or (x, y) in body

        feats = {}
        feats["peligro"] = [float(blocked(hx + dx, hy + dy)) for dx, dy in MOVES.values()]
        feats["manzana"] = [float(ax < hx), float(ax > hx), float(ay > hy), float(ay < hy)]
        feats["direccion"] = [float(u.direction == a) for a in MOVES]
        free = []
        for dx, dy in MOVES.values():
            k, x, y = 0, hx + dx, hy + dy
            while not blocked(x, y):
                k, x, y = k + 1, x + dx, y + dy
            free.append(k / (n - 1))
        feats["espacio"] = free
        feats["longitud"] = [len(u.snake) / (n * n)]
        feats["hambre"] = [u.steps_since_apple / u.max_hunger]
        # La punta de la cola es la casilla que se libera en el siguiente paso: describe hacia
        # dónde se abre el espacio cuando el cuerpo encierra a la cabeza.
        tx, ty = u.snake[-1]
        feats["cola"] = [float(tx < hx), float(tx > hx), float(ty > hy), float(ty < hy)]

        out = [v for f in self.FEATURES for v in feats[f]]
        return np.clip(np.array(out, dtype=np.float32), 0.0, 1.0)


# =========================================================================== TODO 7
class SnakeReward(gym.Wrapper):
    """Recompensa diseñada por vosotros (se aplica sobre la recompensa "sparse").

    Recordad la U2 (diseño de recompensas, efecto cobra): el agente maximizará
    exactamente lo que premiéis, aunque no sea lo que queríais.

    Podéis quedaros con "sparse" si lo justificáis; cambiar la recompensa es una iteración
    más del diario. Si la cambiáis, comprobad que las manzanas suben, no solo el retorno.

    Diseño: "sparse" + shaping basado en potencial (Ng, Harada y Russell, 1999)
        Φ(s) = −distancia_Manhattan(cabeza, manzana) / (2n)        ∈ (−1, 0]
        F    = γ Φ(s′) − Φ(s),   con Φ(s′) = 0 si s′ es terminal o truncado
    No cambia la política óptima y un bucle acercarse-alejarse suma ≈ 0, a diferencia del
    "distance" del entorno (+0,1/−0,1), que se puede explotar (efecto cobra).
    Al comer, la manzana nueva aparece lejos y F es negativo: es correcto, porque Φ es
    función del estado (que incluye la manzana) y la suma sigue telescopando.
    γ debe ser el mismo que el del algoritmo (0,99 por defecto en REINFORCE, A2C y PPO).
    """

    def __init__(self, env: gym.Env, gamma: float = 0.99):
        super().__init__(env)
        self.gamma = gamma
        self._phi = 0.0

    def _potential(self) -> float:
        u = self.env.unwrapped
        hx, hy = u.snake[0]
        ax, ay = u.apple
        return -(abs(ax - hx) + abs(ay - hy)) / (2 * u.grid_size)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._phi = self._potential()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        phi_next = 0.0 if (terminated or truncated) else self._potential()
        reward = float(reward) + self.gamma * phi_next - self._phi
        self._phi = phi_next
        return obs, reward, terminated, truncated, info


# =========================================================================== (hecho)
def make_snake_env(obs: str = "original", reward: str = "sparse", grid_size: int = 12,
                   render_mode: str | None = None) -> gym.Env:
    """Crea el Snake con el diseño elegido."""
    base_reward = reward if reward in ("sparse", "distance") else "sparse"
    env = gym.make(ENV_ID, grid_size=grid_size, reward_mode=base_reward, render_mode=render_mode)
    if obs == "custom":
        env = SnakeObservation(env)
    elif obs != "original":
        raise ValueError("obs debe ser 'original' o 'custom'")
    if reward == "custom":
        env = SnakeReward(env)
    elif reward not in ("sparse", "distance"):
        raise ValueError("reward debe ser 'sparse', 'distance' o 'custom'")
    return env


def evaluate_snake(act, env: gym.Env, n_episodes: int, seed: int,
                   ends: list | None = None) -> tuple[list[float], list[int]]:
    """Juega n partidas con act(obs) -> acción. Devuelve (retornos, manzanas por partida).

    Si se pasa la lista `ends`, añade cómo acabó cada partida (pared, cuerpo, hambre, victoria).
    """
    returns, scores = [], []
    for i in range(n_episodes):
        obs, info = env.reset(seed=seed + i)
        done, ret = False, 0.0
        while not done:
            obs, r, term, trunc, info = env.step(act(obs))
            ret += float(r)
            done = term or trunc
        returns.append(ret)
        scores.append(int(info["score"]))
        if ends is not None:
            ends.append(str(info.get("fin")))
    return returns, scores


def snake_eval_callback(eval_env: gym.Env, out_dir, eval_every: int, n_episodes: int, seed: int):
    """Callback de SB3 que evalúa en manzanas por partida y guarda evaluations.npz
    con el mismo formato que lab_3_3_reinforce.py (results = retornos, scores = manzanas)."""
    from stable_baselines3.common.callbacks import BaseCallback

    from common3 import save_evaluations

    class SnakeEval(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_eval = 0
            self.t, self.r, self.s, self.e = [], [], [], []

        def _evaluate(self):
            act = lambda o: int(self.model.predict(o, deterministic=True)[0])
            ends = []
            rets, scores = evaluate_snake(act, eval_env, n_episodes, seed, ends)
            self.t.append(self.num_timesteps); self.r.append(rets); self.s.append(scores); self.e.append(ends)
            save_evaluations(out_dir, self.t, self.r, scores=self.s, ends=self.e)
            self.logger.record("eval/mean_score", float(np.mean(scores)))
            self.logger.record("eval/mean_reward", float(np.mean(rets)))

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next_eval:
                self._evaluate()
                self.next_eval += eval_every
            return True

        def _on_training_end(self) -> None:
            self._evaluate()

    return SnakeEval()


def design_fingerprint() -> dict:
    """Huella del código de SnakeObservation y SnakeReward, para el diario.

    Se guarda en config.json: así diario.py detecta qué iteraciones cambiaron el código
    del diseño aunque los argumentos (--obs custom, --reward custom) sean los mismos.
    """
    import hashlib
    import inspect

    def h(obj):
        try:
            return hashlib.sha1(inspect.getsource(obj).encode("utf-8")).hexdigest()[:8]
        except (OSError, TypeError):
            return "?"
    return {"obs_code": h(globals()["SnakeObservation"]), "reward_code": h(globals()["SnakeReward"])}


def check_design(obs: str, reward: str, grid_size: int = 12) -> None:
    """Comprobación rápida de un diseño: formas, límites y una partida aleatoria."""
    env = make_snake_env(obs, reward, grid_size)
    o, _ = env.reset(seed=0)
    assert isinstance(env.observation_space, spaces.Box), "la observación debe ser un spaces.Box"
    assert o.dtype == np.float32, f"la observación debe ser float32, no {o.dtype}"
    assert o.shape == env.observation_space.shape, f"forma {o.shape} ≠ observation_space {env.observation_space.shape}"
    done, steps = False, 0
    while not done:
        o, r, term, trunc, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(o), f"observación fuera de observation_space: {o}"
        assert np.isfinite(r), "recompensa no finita"
        done, steps = term or trunc, steps + 1
    print(f"  [OK] diseño obs={obs}, reward={reward}: observación de tamaño {o.shape[0]}, partida de {steps} pasos")
