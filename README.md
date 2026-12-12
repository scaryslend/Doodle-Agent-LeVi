# Doodle-Agent-LeVi

Реализация кастомного игрового окружения **Doodle Jump** на базе стандарта `Gymnasium` и обучение автономного агента с помощью алгоритма **PPO** из библиотеки `Stable-Baselines3`.

## О проекте
Проект выполнен в рамках курса «Обучение с подкреплением». Главная инженерная задача заключалась в преодолении инерционной физики игры и локальных минимумов (бесконечных прыжков на одной платформе).

### Структура репозитория
* `env.py` — кастомное игровое окружение `SB3DoodleJumpEnv` с физикой прыжков, тороидальными границами экрана и системой наград.
* `train.py` — скрипт обучения нейросети PPO и сохранения весов модели.
* `play.py` — запуск визуализации игры обученного агента в окне Pygame.
* `Doodle Jump gym.ipynb` — Изначально реализованный на Jupyter Notebook код.
* `requirements.txt` — список необходимых зависимостей.

## Установка и запуск

1. **Клонируйте репозиторий и установите зависимости:**
   ```bash
   git clone https://github.com/scaryslend/Doodle-Agent-LeVi
   cd Doodle-Agent-LeVi
   pip install -r requirements.txt
   ```

2. **Обучение модели:**
   Запустите скрипт обучения. После завершения в папке появится файл с весами `ppo_doodle_jump.zip`:
   ```bash
   python train.py
   ```

3. **Запуск демонстрации обученного агента:**
   После получения файла модели запустите визуализацию игры:
   ```bash
   python play.py
   ```

# Baselines: Обучение агентов DQN и Rainbow DQN на пиксельной версии Doodle Jump

В данной директории находятся самописные реализации базового алгоритма **DQN** и его модификации **Rainbow DQN** на PyTorch (без использования готовых RL-библиотек вроде Stable-Baselines3 или RLlib), адаптированные для визуальной (пиксельной) версии среды `SB3DoodleJumpEnv`.

## Структура папки `baselines/`

- `wrappers.py` — обёртка `PixelDoodleJumpEnv` для перевода среды в пиксельные наблюдения (`84x84` grayscale, `FrameSkip=3`, `FrameStack=4`) и плотного формирования награды.
- `dqn.py` — реализация базового DQN (архитектура Nature CNN + `ReplayBuffer` + $\varepsilon$-жадная стратегия).
- `rainbow.py` — реализация модификации Rainbow DQN (Double Q-learning, Dueling Network, Distributional RL C51, Prioritized Experience Replay, Noisy Nets, Multi-step returns $n=3$).
- `experiments.ipynb` — Jupyter Notebook с запуском обучения в одинаковых условиях, графиками кривых обучения, тестированием на 50 эпизодах, визуализацией лучших эпизодов (GIF) и выводами.

## Установка зависимостей

Из корневой директории репозитория установите необходимые библиотеки:

```bash
pip install torch numpy gymnasium pygame matplotlib imageio pillow jupyter
```

## Инструкция по запуску экспериментов

### Через Jupyter Notebook
1. Перейдите в директорию `baselines/` и откройте ноутбук:
   ```bash
   cd baselines
   jupyter notebook experiments.ipynb
   ```
   *(либо откройте `baselines/experiments.ipynb` в VS Code).*
2. Выберите Python-окружение с установленным PyTorch и выполните все ячейки последовательно (**Run All**).
3. В результате выполнения:
   - обучится базовый **DQN** и сохранит веса в `checkpoints/dqn_doodle.pt`;
   - обучится **Rainbow DQN** и сохранит веса в `checkpoints/rainbow_doodle.pt`;
   - построятся графики зависимости суммарной награды и максимальной высоты от шагов обучения (`learning_curves.png`);
   - проведётся оценка обоих агентов на 50 тестовых эпизодах и сгенерируются GIF-анимации лучших прохождений (`dqn_agent.gif`, `rainbow_agent.gif`).

## Основные параметры эксперимента
- **Наблюдения:** стек из 4 кадров `(4, 84, 84)` типа `uint8` (`FrameSkip = 3`).
- **Бюджет обучения:** `300 000` шагов среды (`num_envs = 4`, `seed = 42`).
- **Общие гиперпараметры:** `learning_rate = 1e-4`, `gamma = 0.99`, `batch_size = 64`, `buffer_size = 100 000`, `target_network_frequency = 1000`.

## Результат работы обоих агентов
- Из графиков видно, что агент на алгоритме Rainbow обучается быстрее.
- Оба графика выходят на плато, т.к. агент был ограничен по времени на каждом забеге, чтобы обучение не затянулось.

![Сравнение DQN и Rainbow](baselines/learning_curves.png)
