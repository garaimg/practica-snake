#!/usr/bin/env bash
# Lanza UNA iteración del diario con dos commits que dejan constancia del proceso:
#
#   1) "itNN: ficha"      DIARIO.md + código ANTES de entrenar (hipótesis, cambio y predicción)
#   2) "itNN: resultado"  logs + tabla de diario.py DESPUÉS de entrenar
#
# Así el historial de git demuestra que la predicción se escribió antes de ver el resultado.
# Después, rellenad «Resultado» y «Decisión» en DIARIO.md y haced:  ./itera.sh --cerrar itNN_nombre
#
# Uso (desde esta carpeta):
#   ./itera.sh it01_original --obs original --seeds 0,1 --steps 100000
#   ./itera.sh it02_custom   --obs custom   --seeds 0,1 --steps 100000
#   ./itera.sh it09_ref --sb3 --obs custom --seeds 0-4            # A2C y PPO de SB3
#   ./itera.sh --cerrar it02_custom                                # commit de resultado + decisión
#
# Intérprete: PY=... ./itera.sh ...   (por defecto, el del entorno conda "rl" si existe)
set -euo pipefail
cd "$(dirname "$0")"

if [[ -x "$HOME/miniconda3/envs/rl/bin/python" ]]; then DEFAULT_PY="$HOME/miniconda3/envs/rl/bin/python"; else DEFAULT_PY=python; fi
PY="${PY:-$DEFAULT_PY}"
DIARIO=DIARIO.md
TABLA=tabla_diario.md

if [[ $# -lt 1 ]]; then sed -n '2,20p' "$0"; exit 1; fi

if [[ "$1" == "--cerrar" ]]; then
    TAG="${2:?falta la iteración: ./itera.sh --cerrar itNN_nombre}"
    git add "$DIARIO" "$TABLA" *.py logs/lab_3_3 2>/dev/null || true
    git commit -m "$TAG: resultado y decisión" || echo "(nada nuevo que guardar)"
    exit 0
fi

TAG="$1"; shift
SCRIPT=lab_3_3_reinforce.py
if [[ "${1:-}" == "--sb3" ]]; then SCRIPT=lab_3_3_referencia_sb3.py; shift; fi

[[ "$TAG" =~ ^it[0-9]{2}_ ]] || { echo "El tag debe ser itNN_nombre (p. ej. it03_sin_espacio)"; exit 1; }
if [[ -d "logs/lab_3_3/$TAG" || -n "$(compgen -G "logs/lab_3_3/${TAG}_*" || true)" ]]; then
    echo "Ya existe logs/lab_3_3/$TAG: usad otro número de iteración."; exit 1
fi
# La ficha tiene que estar escrita (con predicción) antes de lanzar.
if ! grep -q "$TAG" "$DIARIO"; then
    echo "DIARIO.md no tiene la ficha de $TAG. Escribid hipótesis, cambio y predicción antes de lanzar."; exit 1
fi

echo ">> Commit de la ficha (antes de entrenar)"
git add "$DIARIO" *.py
git commit -m "$TAG: ficha (hipótesis, cambio y predicción)" || echo "(sin cambios en la ficha)"

echo ">> Entrenando: $PY $SCRIPT $* --tag $TAG"
"$PY" "$SCRIPT" "$@" --tag "$TAG"

echo ">> Tabla del diario"
"$PY" diario.py logs/lab_3_3 --out "$TABLA"

git add logs/lab_3_3 "$TABLA"
git commit -m "$TAG: logs" || true
cat <<EOF

Siguiente:
  1) Mirad jugar al agente:  $PY lab_3_3_reinforce.py <--obs ...> --watch logs/lab_3_3/$TAG/seed_0/policy.pt
  2) Pegad la fila de $TABLA en la ficha de $TAG y escribid Resultado y Decisión.
  3) ./itera.sh --cerrar $TAG
EOF
