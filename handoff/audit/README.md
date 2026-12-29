# Аудит kirilledition/g

29 декабря 2026 · [main на 15030869](https://github.com/kirilledition/g/commit/150308694bdab3149765e3d24f57fb685862b79e)

> Исторический снимок до слияния [PR #215](https://github.com/kirilledition/g/pull/215). Числа, результаты проверок и рекомендации относятся к указанной ревизии.

## Что рассмотреть в первую очередь

1. Зафиксировать результат проверки CI. Сбой SIGILL воспроизвёлся дважды. В [PR #214](https://github.com/kirilledition/g/pull/214) переносимая сборка и обязательная проверка ci прошли успешно.
2. Отдельно разобрать две оптимизации из `codex/performance-survey-9fe5dd1f`. Оба коммита отсутствуют в истории main. Сначала проверить на CPU, затем на GPU.
3. Свести в один список недостающие тесты из #212, #213 и веток `publication-*`. Полное слияние заново откроет уже решённые вопросы точности и формата данных.
4. Закрыть устаревшие PR Dependabot как заменённые. Проверить новые предложения относительно текущих файлов блокировки. Отдельно принять решение по лицензиям.

## Ветки и открытые PR

На момент проверки 383 ветки, включая main. У 203 других веток последний коммит уже входит в main. Ещё 179 веток проверены пробным слиянием через Git без изменения рабочего каталога. У 172 обнаружены конфликты, 7 сливаются технически чисто. Отсутствие конфликта ничего не говорит о корректности вычислений.

| Группа | Число | Как трактовать |
|---|---:|---|
| main | 1 | Основная ветка |
| Полностью входят в main | 203 | Кандидаты на удаление после сверки рабочих копий |
| Декабрьские вне main | 34 | Три независимые вершины, в том числе цепочка из 32 веток |
| Открытые ветки Dependabot | 18 | Все 18 предложений уже покрыты текущими версиями |
| Прочие ветки с совпадающими патчами | 26 | У каждого отдельного коммита нашёлся эквивалент в main по стабильному patch-id |
| Остальные исторические | 101 | Проверить выборочно, оставить резервные копии до сверки |

[Полный список](g-branches.csv) содержит SHA, даты коммитов, расхождение с main в коммитах, пути конфликтов и ссылки на GitHub. Дата коммита не отражает последнюю работу в незакоммиченных файлах. За активные приняты декабрьские ветки вне main и все открытые PR.

### Три декабрьских направления

**Производительность.** [43441aee](https://github.com/kirilledition/g/tree/43441aee) на 2 коммита впереди и на 16 позади. 5 конфликтующих файлов. Начать с [39169845](https://github.com/kirilledition/g/commit/39169845) и побитовой проверки декодирования. Вторым перенести [43441aee](https://github.com/kirilledition/g/commit/43441aee) и проверить повторное использование памяти GPU, инвалидирование кэша и совпадение результатов. [Замеры](https://github.com/kirilledition/g/blob/43441aee/documentation/development/gpu-architecture-review-2026-12-23.md) относятся к прототипу. Повторить парные прогоны на актуальном main с тем же набором данных и оборудованием.

**Step 2 и публикация.** Все 30 веток `codex/publication-*` продолжают два открытых PR. Порядок в истории такой — [#212](https://github.com/kirilledition/g/pull/212) → [#213](https://github.com/kirilledition/g/pull/213) → [54eac825](https://github.com/kirilledition/g/tree/54eac825). Между #213 и последней вершиной 43 коммита. Вся цепочка восходит к `9fe5dd1f`. У вершины 54 собственных коммита, 54 пропущенных из main, 110 конфликтующих файлов. Сохранять конечный снимок и исходные материалы исследований.

- **#212** прошёл [свой CI](https://github.com/kirilledition/g/actions/runs/46618564170). Относительно текущего main конфликтуют 15 файлов. Сверить [публичный CPU-тест в CI](https://github.com/kirilledition/g/blob/9e6c7449/.github/workflows/pr-ci.yml#L235-L237), оставить данные о прогонах с их исходным SHA. Пилот LDL-C выделить отдельно, если он ещё актуален.
- **#213** остаётся черновиком и включает все четыре коммита #212. В [CI](https://github.com/kirilledition/g/actions/runs/50459128437) упал этап форматирования. Относительно main конфликтуют 58 файлов. Сверить [список проверок](https://github.com/kirilledition/g/blob/838b9014/documentation/development/step2-correctness-handoff.md). В [cd7f4544](https://github.com/kirilledition/g/commit/cd7f4544) уже реализована часть обоих PR. Закрыть их как заменённые после переноса недостающих проверок.
- Начать с граничных случаев в [test_firth_selection.py](https://github.com/kirilledition/g/blob/54eac825/tests/test_firth_selection.py), [test_qt_sample_masks.py](https://github.com/kirilledition/g/blob/54eac825/tests/test_qt_sample_masks.py) и [test_dosage_precision.py](https://github.com/kirilledition/g/blob/54eac825/tests/test_dosage_precision.py). Ветка и main расходятся в точности выбора кандидатов Firth и выходной схеме. Сначала зафиксировать ожидаемые результаты, затем принимать изменения алгоритма. Проверить [расхождения эталонных режимов](https://github.com/kirilledition/g/blob/54eac825/documentation/development/step2-study-protocol.md#L97-L138).
- Для новых переносов повторить обычную проверку, Rust и CPU-тесты, сравнение с публичным примером, затем GPU и обязательную внешнюю проверку на том же коммите. На кластере запускать сборки и большие тесты через SLURM.

**Лицензирование.** [49c7fc6c](https://github.com/kirilledition/g/blob/49c7fc6c/licensing/availability.md) меняет только README и описание планов. Нужна отдельная договорённость владельца по условиям распространения и соответствию описанного снимка текущей версии.

### Все 18 PR Dependabot

Все 18 можно закрыть без слияния. У 17 есть конфликты с main. В #164 предложена уже используемая версия checkout. Для Python и Rust в lock-файлах закреплены более новые версии. Для обновлений Nix и двух действий GitHub ниже проверено, что зафиксированные сейчас ревизии происходят от предложенных коммитов. Ссылки на сравнения ведут в исходные репозитории зависимостей.

| PR | Предложение | Текущее состояние или действие | CI ветки |
|---|---|---|---|
| [#211](https://github.com/kirilledition/g/pull/211) | rust-overlay from `afacd68` to `42076d1` | [rust-overlay · новее на 71 коммит](https://github.com/oxalica/rust-overlay/compare/42076d1c6a0fb405ed04f9a674e4a8f69de62ba3...59def1d7dacad833286281f8bfa4c8da6a549088) | прошёл |
| [#210](https://github.com/kirilledition/g/pull/210) | nixpkgs from `b5aa0fb` to `fe13242` | [nixpkgs · есть более новый SHA](https://github.com/NixOS/nixpkgs/compare/fe13242281a67641c0102cdb1087f0ebe586c7df...08188e72276848880a783b2a36619fe3766f3173) | прошёл |
| [#209](https://github.com/kirilledition/g/pull/209) | flake-utils from `11707dc` to `b7a79d3` | [flake-utils · новее на 2 коммита](https://github.com/numtide/flake-utils/compare/b7a79d3fea1e214f6d668d521cecec0c01e26544...cd489559845d81f673a12885576016c65cbe9363) | прошёл |
| [#191](https://github.com/kirilledition/g/pull/191) | taiki-e/install-action from 2.84.0 to 2.86.6 | install-action · уже 2.91.12 | прошёл |
| [#188](https://github.com/kirilledition/g/pull/188) | rui314/setup-mold from 9c9c13bf to 7e4f20ad | [setup-mold · есть более новый SHA](https://github.com/rui314/setup-mold/compare/7e4f20ad28a2e8ca6fd0892ccf72e2abb706b9c3...339e96b4ff1f3bd865856ba4cbbe8818a7acb038) | прошёл |
| [#186](https://github.com/kirilledition/g/pull/186) | Swatinem/rust-cache from e18b4977 to f0d9c388 | [rust-cache · уже 2.9.3](https://github.com/Swatinem/rust-cache/compare/f0d9c3887740aee45f6153b24b3a6b815192ec16...d1527c8f67ef9af357290475d4af4b0fab8f12e0) | прошёл |
| [#185](https://github.com/kirilledition/g/pull/185) | astral-sh/setup-uv from 7.6.0 to 10.0.1 | setup-uv · уже 10.4.2 | прошёл |
| [#172](https://github.com/kirilledition/g/pull/172) | pyo3 from 0.29.0 to 0.29.1 | pyo3 · уже 0.30.1 | прошёл |
| [#167](https://github.com/kirilledition/g/pull/167) | cc from 1.3.0 to 1.4.0 | cc · уже 1.16.0 | прошёл |
| [#169](https://github.com/kirilledition/g/pull/169) | toml from 1.1.3+spec-1.1.0 to 1.1.4+spec-1.1.0 | toml · уже 1.2.3 | прошёл |
| [#164](https://github.com/kirilledition/g/pull/164) | actions/checkout from 6.1.0 to 7.0.1 | checkout · уже 7.0.1 | прошёл |
| [#157](https://github.com/kirilledition/g/pull/157) | clap from 4.6.2 to 4.6.3 | clap · уже 4.6.10 | прошёл |
| [#155](https://github.com/kirilledition/g/pull/155) | serde_json from 1.0.150 to 1.0.151 | serde_json · уже 1.0.157 | прошёл |
| [#178](https://github.com/kirilledition/g/pull/178) | ruff from 0.15.22 to 0.16.1 | ruff · уже 0.17.8 | ошибка |
| [#176](https://github.com/kirilledition/g/pull/176) | zensical from 0.0.51 to 0.0.52 | zensical · уже 0.1.8 | прошёл |
| [#173](https://github.com/kirilledition/g/pull/173) | polars from 1.43.0 to 1.43.2 | polars · уже 2.2.0 | прошёл |
| [#171](https://github.com/kirilledition/g/pull/171) | skylos from 4.30.0 to 4.32.0 | skylos · уже 5.13.0 | прошёл |
| [#165](https://github.com/kirilledition/g/pull/165) | ty from 0.0.62 to 0.0.65 | ty · уже 1.5.0 | ошибка |

Пять обновлений для каждой из трёх экосистем уже заполняют лимиты в [dependabot.yml](https://github.com/kirilledition/g/blob/15030869/.github/dependabot.yml). У Nix открыты три. Разумно группировать небольшие обновления в пределах каждой экосистемы и оставлять крупные переходы для самостоятельной проверки.

## Как устроен проект

В Git отслеживается 1 312 файлов. Каталог `reference/` содержит 672, из них 671 относится к модифицированной эталонной реализации REGENIE. В каталоге `data/` отслеживается только .gitignore.

| Раздел | Зачем нужен | Рекомендация |
|---|---|---|
| `src/g`, `src/binding` | Python/JAX, типы и PyO3 | Сохранить синхронизацию с `_core.pyi` |
| `crates/`, `native/`, `vendor/openxla/` | 11 Rust-крейтов, CUDA, общие заголовки, внешний FFI | Сохранить проверки границ пакетов и происхождения сгенерированных файлов |
| `tests/`, `reference/` | Корректность и сравнение с REGENIE | Не удалять по размеру. Сборка эталона доступна из Justfile |
| `tooling/`, `Justfile`, `scripts/` | Hydra, инструменты, бенчмарки, SLURM и обновление сводки README | После удаления Symphony остался один скрипт обслуживания |
| `deploy/workbench/`, `.dockerignore` | Docker и задания WDL | Сохранить раздельную переносимую сборку |
| `flake.nix`, `flake.lock`, `.python-version`, `pyproject.toml`, `uv.lock` | Среда, интерпретатор, зависимости и сборка Python | Основная версия Python 3.15. Отдельно стоит проверять установку на 3.14 |
| `Cargo.toml`, `Cargo.lock`, `.cargo/config.toml`, `rust-toolchain.toml` | Rust 1.101.0, зависимости и оптимизации | На разных CPU не использовать один каталог нативной сборки |
| Ruff, ty, `rustfmt.toml`, `clippy.toml`, `.clang-*` | Формат, линтинг и типы для трёх языковых групп | Сохранить. Действующий скрипт теперь тоже проверяется Ruff |
| `.github/`, `codecov.yml` | CI, владельцы, документация, обновления, проверка сборок, покрытие | Покрытие измеряется, но job `ci` его не требует |
| `documentation/`, `zensical.toml` | Сайт проекта | Проверить, предназначены ли семь страниц scratchpad для публикации. Исключение из триггера сборки не исключает файлы из сайта |
| `AGENTS.md`, `.codex/` | Правила, три вспомогательные роли и навык поиска документации | Роли Spark можно оставить отдельно от удалённой автоматизации |
| `results/` | Обычно игнорируется | Два июльских отчёта уже отслеживаются. При необходимости перенести в архив документации |

### Изменения и оставшиеся вопросы

- [e2e952a6](https://github.com/kirilledition/g/commit/e2e952a6) удаляет интеграцию Symphony и Linear, включая навыки commit, pull, push, linear и пять команд Justfile. В истории их добавил [7dd7fc3c](https://github.com/kirilledition/g/commit/7dd7fc3c). Настроек Caveman в проекте не обнаружено.
- Context7 установлен только в проектное окружение [Nix](https://github.com/kirilledition/g/blob/15030869/flake.nix#L121). [Навык find-docs](https://github.com/kirilledition/g/blob/15030869/.codex/skills/find-docs/SKILL.md) использует CLI. В проекте задан приоритет find-docs. На машине с Nix работает `nix develop --command ctx7 --version`. На машине без Nix проектный навык сам ничего не устанавливает.
- [just check](https://github.com/kirilledition/g/blob/15030869/Justfile#L694) применяет форматирование и исправления. Стоит отделить команды исправления от проверок и использовать единый набор проверок локально и в CI. Среди семи дополнительных локальных проверок в PR CI явно вызываются только две. Пропущены проверки PyO3, значений параметров по умолчанию, экспорта из `__init__`, архитектуры Rust и Justfile.
- `dev-bootstrap` и `dev-bootstrap-gpu` пока выполняют одни и те же команды. Их можно заменить одним рецептом с совместимым псевдонимом. Проверить необходимость группы `cpu`, ручного Skylos и плагина mkdocstrings перед удалением.
- Локально прошли `just check`, `just test` (947 успешно, 34 пропуска, 13 предупреждений), `just docs-build`, проверка рендеринга, 42 пункта навигации, проверка CLI на реальном запросе. Полная внешняя проверка на GPU в аудит не входила.

### Сборки CI

[Запуск](https://github.com/kirilledition/g/actions/runs/52459254465) начался после отправки. [В первой попытке упаковки](https://github.com/kirilledition/g/actions/runs/52459254465/job/162283896145) восстановлен точный кэш Rust. Затем сборочный скрипт PyO3 и компилятор в библиотеке serde_derive завершились с SIGILL при флагах `-Ctarget-cpu=native`. Возможная причина — различие доступных инструкций CPU. Модели процессоров обеих машин не установлены.

[Повторный запуск](https://github.com/kirilledition/g/actions/runs/52459254465/job/162290000615) воспроизвёл сбой с тем же ключом кэша. В [PR #214](https://github.com/kirilledition/g/pull/214) для Linux CI и ежемесячного задания задана базовая цель x86-64. Локальная сборка и SLURM сохранили свои оптимизации. С новыми флагами локально собраны sdist и wheel. Пакет установлен в чистом окружении, проверены `g --help` и `g regenie --help`. В GitHub Actions ключ кэша поменялся. Прошли [упаковка](https://github.com/kirilledition/g/actions/runs/52460688243/job/162288617853) и [обязательная проверка](https://github.com/kirilledition/g/actions/runs/52460688243/job/162293041462). PR слит после проверки. Ветка слияния больше не числится в GitHub. Ежемесячное задание отдельно не запускалось.

После слияния на `15030869` повторно прошли [обязательная проверка ci](https://github.com/kirilledition/g/actions/runs/52462215688/job/162297406405), [сборка и установка](https://github.com/kirilledition/g/actions/runs/52462215688/job/162293574466) и [документация](https://github.com/kirilledition/g/actions/runs/52462215701). Сбор покрытия выполняется независимо от результата обязательной проверки.
