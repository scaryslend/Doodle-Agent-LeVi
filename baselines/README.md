---

### 4. `baselines/README.md`
Краткая инструкция по запуску (требуется по п. 3 задания):

```markdown
# Baselines: DQN и Rainbow DQN на пиксельной версии Doodle Jump

## Структура директории
- `wrappers.py` — пиксельная обёртка над `SB3DoodleJumpEnv` (`84x84` grayscale, `FrameSkip=2`, `FrameStack=4`).
- `dqn.py` — самописная реализация базового DQN (Nature CNN + ReplayBuffer).
- `rainbow.py` — самописная реализация Rainbow DQN (Double DQN + Dueling + C51 + PER + Noisy Nets + N-step).
- `experiments.ipynb` — ноутбук с обучением обоих агентов в одинаковых условиях, графиками, визуализацией эпизодов и выводами.

## Установка зависимостей
```bash
pip install torch numpy gymnasium pygame matplotlib imageio pillow

## Запуск экспериментов

1. Откройте baselines/experiments.ipynb в Jupyter Notebook / VS Code и выполните все ячейки последовательно (Run All).
2. Либо запустите обучение напрямую из консоли из папки baselines/:

`python dqn.py`
`python rainbow.py`
