<h1 align="center">Трансформація дискусій про російсько-українську війну в Reddit</h1>

<p align="center"><strong>Обчислювальне суспільствознавство · НаУКМА · Команда 3</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-analysis-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Apache_Spark-Databricks-E25A1C?logo=apachespark&logoColor=white" alt="Apache Spark">
  <img src="https://img.shields.io/badge/Google_Colab-notebooks-F9AB00?logo=googlecolab&logoColor=white" alt="Google Colab">
  <img src="https://img.shields.io/badge/Reddit-3_communities-FF4500?logo=reddit&logoColor=white" alt="Reddit">
</p>

<p align="center">
  <a href="https://GalacticGlow.github.io/CSS_reddit/">
    <img src="https://img.shields.io/badge/Presentation-interactive-526D82?logo=githubpages&amp;logoColor=white" alt="Interactive presentation">
  </a>
</p>

<p align="center"><strong>Гулідов Артем · Заєць Анастасія · Миргородська Діана</strong><br>Викладач: Андрій Курочкін</p>

<p align="center">
<a href="https://drive.google.com/drive/folders/1aZABd15DiGJmmHDnvBbyvdHK6maADfyr"><strong>Дані дослідження (css_dataset)</strong></a> ·
<a href="https://drive.google.com/drive/folders/1Ka-tXYwQ4wP-PCKzciObshV0LVsTR76a"><strong>Робочі матеріали (dataset)</strong></a>
</p>

---

## Зміст

- [Про дослідження](#про-дослідження)
- [Початкова підготовка та ML](#початкова-підготовка-та-ml)
- [Навчальні дані та збережені моделі](#навчальні-дані-та-збережені-моделі)
- [Аналітичні ноутбуки](#аналітичні-ноутбуки)
- [Дані та запуск](#дані-та-запуск)
- [Середовища та залежності](#середовища-та-залежності)
- [Обмеження](#обмеження)

## Про дослідження

Досліджуємо, як змінилися масштаб, склад аудиторій та зміст дискусій про російсько-українську війну у r/europe, r/ukraine та r/worldnews. Порівнюємо однакові календарні місяці 2022 і 2026 років, а не неперервний часовий ряд за чотири роки.

| Параметр | Значення |
| --- | --- |
| Початковий розмічений корпус | 17 336 939 записів |
| Точні дублікати | 15 500 |
| Очищений корпус | 17 321 439 коментарів, 13 колонок |
| Повне часове покриття | Березень–грудень 2022; січень–серпень 2026 |
| Основне вікно порівняння | Березень–серпень обох років |
| Коментарі у спільному вікні | 12 059 890 |
| Основний аналітичний файл | `comments_labeled_FULL_clean.parquet` |

| Спільнота | Бер.–серп. 2022 | Бер.–серп. 2026 |
| --- | ---: | ---: |
| r/europe | 857 250 | 664 511 |
| r/ukraine | 2 453 707 | 126 209 |
| r/worldnews | 6 198 219 | 1 759 994 |
| **Усього** | **9 509 176** | **2 550 714** |

## Початкова підготовка та ML

### Підготовка вихідних даних

| Файл | Призначення та виконані операції | Середовище |
| --- | --- | --- |
| [`decompression_and_subreddit_filtering.py`](data_processing/initial_filtering/decompression_and_subreddit_filtering.py) | - Потокове розпакування вихідних архівів Reddit у форматі `.zst`.<br>- Зчитування JSON-записів, відбір r/europe, r/ukraine та r/worldnews і необхідних полів.<br>- Збереження відібраних коментарів та дописів у CSV. | Python / zstd / orjson |
| [`Bronze.ipynb`](data_processing/bronze/Bronze.ipynb) | - Завантаження вихідних CSV з коментарями та дописами Reddit.<br>- Створення двох Delta-таблиць для подальшої обробки в Apache Spark. | Databricks / Spark |
| [`Silver.ipynb`](data_processing/silver/Silver.ipynb) | - Відбір необхідних метаданих коментарів і дописів.<br>- Видалення повторів за ідентифікатором, фільтрація ID та перетворення часу створення на формат дати й часу.<br>- Експорт підготовлених таблиць у CSV. | Databricks / PySpark |

### Навчання моделей та автоматична розмітка

| Файл | Призначення та виконані операції | Інструменти |
| --- | --- | --- |
| [`create_sample.py`](ml/create_sample.py) | **Формування навчальної вибірки.**<br>- Випадковий відбір до 250 коментарів на спільноту й рік та до 400 додаткових кандидатів за воєнними ключовими словами.<br>- Об'єднання, усунення повторів за `comment_id` та експорт вибірки (ліміт 5 000 записів). | Databricks / PySpark |
| [`reddit_labeling_gemini.py`](ml/reddit_labeling_gemini.py) | **Початкова автоматична розмітка.**<br>- Розмітка заголовків дописів і текстів коментарів через Gemini: `war_related`, `ukraine_stance`, `russia_stance`, `western_support_stance`, `war_position`, оцінка впевненості.<br>- Пакетна обробка по 10 записів та проміжне збереження результатів. | Python / Google Gen AI SDK / pandas |
| [`train_roberta.py`](ml/train_roberta.py) | **Навчання моделі для визначення наявності позиції щодо України.**<br>- Об'єднання заголовка допису та тексту коментаря, формування двох класів: позиція застосовна / не застосовна.<br>- Стратифіковане розбиття 80/20, токенізація (до 512 токенів) і донавчання попередньо навченої RoBERTa-base.<br>- Вибір найкращої версії моделі за F1 для застосовного класу та збереження моделі й токенізатора. | PyTorch / Transformers |
| [`sentence_transformer_models.py`](ml/sentence_transformer_models.py) | **Навчання моделей для визначення змісту позиції.**<br>- Перетворення заголовка й тексту коментаря на числовий вектор за допомогою MPNet (768 ознак, що представляють зміст тексту).<br>- Навчання чотирьох окремих моделей логістичної регресії: ставлення до України, росії, західної підтримки України та загальна позиція щодо війни.<br>- Збалансовані ваги класів, окреме стратифіковане розбиття 80/20 та оцінювання кожної моделі.<br>- Навчання фінальних класифікаторів на всіх доступних для відповідної цілі розмічених даних та збереження моделей. | Sentence Transformers / scikit-learn |
| [`run_inference.py`](ml/run_inference.py) | **Застосування навчених моделей до корпусу коментарів.**<br>- RoBERTa спочатку визначає, чи застосовна класифікація позиції щодо України (поріг імовірності 0,5).<br>- Для коментарів, які пройшли цей відбір, MPNet формує вектори, а чотири моделі логістичної регресії визначають відповідні позиції. Для інших записів усі чотири позиції отримують мітку `not_applicable`.<br>- Обробка блоками по 2 000 записів, запис прогнозів та їхніх оцінок впевненості в CSV. Підтримується продовження перерваного запуску. | PyTorch / Transformers / Sentence Transformers / scikit-learn |

## Навчальні дані та збережені моделі

| Файл | Призначення |
| --- | --- |
| [`data_sample.csv`](ml_artifacts/data_sample.csv) | Початкова вибірка для автоматичної розмітки Gemini. |
| [`data_sample_processed.csv`](ml_artifacts/data_sample_processed.csv) | 3 889 реальних коментарів із початковими автоматичними мітками. |
| [`model_training_data_final.csv`](ml_artifacts/model_training_data_final.csv) | 4 359 записів: 3 889 реальних і 470 синтетичних прикладів. Синтетичні записи використовуються для трьох класифікаторів ставлення, а не для загальної позиції щодо війни. |
| [`mpnet_embeddings.npy`](ml_artifacts/mpnet_embeddings.npy) | Збережені 768-вимірні MPNet-вектори для 4 359 навчальних записів. |
| [`ukraine_stance_logreg.joblib`](ml_artifacts/stance_models/ukraine_stance_logreg.joblib) | Навчена логістична регресія для ставлення до України. |
| [`russia_stance_logreg.joblib`](ml_artifacts/stance_models/russia_stance_logreg.joblib) | Навчена логістична регресія для ставлення до Росії. |
| [`western_support_stance_logreg.joblib`](ml_artifacts/stance_models/western_support_stance_logreg.joblib) | Навчена логістична регресія для ставлення до західної підтримки України. |
| [`war_position_logreg.joblib`](ml_artifacts/stance_models/war_position_logreg.joblib) | Навчена логістична регресія для загальної позиції щодо війни. |
| [`evaluation_reports.json`](ml_artifacts/stance_models/evaluation_reports.json) | Збережені результати внутрішнього оцінювання чотирьох класифікаторів. |

Внутрішні метрики цих моделей не замінюють незалежну перевірку прогнозів на реальних коментарях у ноутбуці `04b`.

## Аналітичні ноутбуки

Натискання назви відкриває файл на GitHub. Кнопка **Open in Colab** відкриває той самий ноутбук у Google Colab. Для повторного запуску потрібно підключити дані з Google Drive.

| Ноутбук | Що зроблено | Запуск |
| --- | --- | --- |
| [EDA Part I — Activity & Audiences](notebooks/03_eda_part1_with_evidence.ipynb)<br><br>`03_eda_part1_with_evidence.ipynb` | - Масштаб дискусій, MAU, інтенсивність участі, розподіл активності.<br>- Persistence, cohort retention, часові піки та перетин аудиторій.<br>- Зовнішні джерела та довжина коментарів (додаткові показники).<br>- Перевірки за різних порогів активності, зважування когорт і локального базового рівня. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticGlow/CSS_reddit/blob/main/notebooks/03_eda_part1_with_evidence.ipynb) |
| [EDA Part II — Themes, Positions & Language](notebooks/03_eda_part2_with_evidence.ipynb)<br><br>`03_eda_part2_with_evidence.ipynb` | - П’ять автоматичних міток, частка воєнних коментарів, 13 словникових тем.<br>- Позиції, тематичні профілі, біграми й триграми.<br>- Однакові ваги місяців, фіксовані ваги спільнот, збалансована вибірка та перевірка шести фраз на повному корпусі. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticGlow/CSS_reddit/blob/main/notebooks/03_eda_part2_with_evidence.ipynb) |
| [ML Pipeline Audit](notebooks/04a_ml_pipeline_audit.ipynb)<br><br>`04a_ml_pipeline_audit.ipynb` | - Відтворення логіки початкового навчання за кодом і документацією.<br>- Баланс класів, пропущені та повторені тексти, синтетичне доповнення.<br>- Відмінність між war relevance і stance applicability; попередня ручна перевірка.<br>- Обґрунтування дизайну незалежної валідації. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticGlow/CSS_reddit/blob/main/notebooks/04a_ml_pipeline_audit.ipynb) |
| [Independent ML Validation](notebooks/04b_ml_validation.ipynb)<br><br>`04b_ml_validation.ipynb` | - Стратифікована вибірка 480 коментарів; незалежні Gemini та GPT.<br>- Ручна перевірка 120 коментарів.<br>- Accuracy, precision, recall, macro F1, Cohen’s kappa, confusion matrices, baseline, зважені оцінки та парні порівняння.<br>- Аналіз невизначених відповідей і типових розбіжностей. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticGlow/CSS_reddit/blob/main/notebooks/04b_ml_validation.ipynb) |
| [Social Analysis](notebooks/05_social_analysis.ipynb)<br><br>`05_social_analysis.ipynb` | - Повернення авторів з урахуванням початкової активності, стандартизація й bootstrap.<br>- Зміни уваги до війни серед тих самих авторів.<br>- Зважування за авторами та коментарями, внесок входу/виходу аудиторії.<br>- Перевірки порогів активності та виключення top-20 акаунтів. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticGlow/CSS_reddit/blob/main/notebooks/05_social_analysis.ipynb) |
| [Publishing Roles](notebooks/06_publishing_roles.ipynb)<br><br>`06_publishing_roles.ipynb` | - Зіставлення дописів і коментарів за ID.<br>- Концентрація публікацій, роль публікаторів, перетин ролей.<br>- Розрахунок частки дописів і коментарів, створених активними публікаторами. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticGlow/CSS_reddit/blob/main/notebooks/06_publishing_roles.ipynb) |
| [Theme Validation](notebooks/07_theme_validation.ipynb)<br><br>`07_theme_validation.ipynb` | - Сліпа LLM-розмітка 60 коментарів (30 зі збігом словника і 30 без).<br>- Ручна розмітка 12 коментарів, порівняння тематичних множин і статусів.<br>- Перевірка пропусків словника, а не заміна його міток. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticGlow/CSS_reddit/blob/main/notebooks/07_theme_validation.ipynb) |
| [External Event Alignment](notebooks/08_event_alignment.ipynb)<br><br>`08_event_alignment.ipynb` | - Незалежний календар 23 засідань Ради Безпеки ООН щодо України.<br>- Порівняння активності з медіаною відповідних днів тижня у ±28 днів.<br>- Перевірка дня події, наступного дня та збігу з дев’ятьма піками 2026 року. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticGlow/CSS_reddit/blob/main/notebooks/08_event_alignment.ipynb) |

## Дані та запуск

Посилання на дані дослідження та робочі матеріали наведено на початку README. Навчальні вибірки та збережені моделі логістичної регресії доступні в [`ml_artifacts/`](ml_artifacts/).

### Повторний запуск аналізу

1. Відкрити потрібний ноутбук через **Open in Colab**.
2. Підключити Google Drive та налаштувати шляхи до необхідних даних.
3. Виконати комірки ноутбука послідовно. Для ноутбука 08 спочатку виконати EDA Part I; для повторного оцінювання у 04b та 07 використовувати збережені анотації.

### Початкова підготовка та ML

Для запуску з вихідних архівів виконати початкову фільтрацію, обробку Bronze / Silver, формування та розмітку навчальної вибірки, навчання моделей і пакетне прогнозування. Необхідно налаштувати локальні шляхи, середовище Databricks, доступ до Gemini API та ваг моделей.

Повне відтворення початкового ML-пайплайну потребує додаткового уточнення процедури синтетичного доповнення, доступу до ваг RoBERTa або повторного навчання, а також правила формування фінальної мітки `war_related` та об'єднання прогнозів. Аналітичні ноутбуки можна запускати на готовому корпусі за наявності необхідних вхідних даних.

## Середовища та залежності

| Етап | Основні інструменти |
| --- | --- |
| Початкова фільтрація | Python, orjson, встановлена утиліта `zstd` (доступна в PATH) |
| Bronze / Silver / create_sample | Databricks, Apache Spark, PySpark, Delta |
| Gemini-розмітка | Python, google-genai, pandas, доступ до Gemini API |
| ML | Python, PyTorch, Transformers, Datasets, Sentence Transformers, scikit-learn, pandas, NumPy, joblib, tqdm |
| Аналітика та валідація | Google Colab, pandas, NumPy, PyArrow, DuckDB, Matplotlib, Seaborn, scikit-learn, ipywidgets, IPython, psutil, nbformat, nbconvert |

## Обмеження

- Reddit не є репрезентативною вибіркою населення, а акаунт не обов’язково відповідає одній людині.
- Автоматичні мітки описують тексти коментарів, а не підтверджені переконання авторів. Внутрішня оцінка моделей не замінює незалежної валідації.
- Синтетичні навчальні приклади не є реальними спостереженнями Reddit. Рідкісні класи недостатньо представлені у ручній перевірці.
- Словникова відсутність збігу не означає відсутність теми; пілот 07 не є оцінкою тематичного покриття всього корпусу.
- Зіставлення активності з календарем ООН є описовим, а не причинним аналізом.
- Для публічного поширення текстів коментарів з ідентифікаторами й індивідуальними політичними мітками необхідно перевірити умови доступу та вимоги до приватності.
