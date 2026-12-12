---
title: Homework 4 - Ukrainian School Math with Small LLMs
author: Oleksandr Lykhanskyi
course: Artificial Intelligence · UCU
date: 2026-10-12
---

# Розв’язання задач з математики для 5 класу за допомогою SLM

## 1. Private Leaderboard

Score: 0.74719

## 2. Inference і промптинг

На валідаційній вибірці (**300 задач**) я виміряв бенчмарк показники для двох моделей у 4-бітній квантизації:
1. **`google/gemma-3-4b-it`**
2. **`INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`** (`mamay`)

Для кожної моделі я використовував **3 стратегії промптингу** (сумарно 6 конфігурацій):
* **`zero_shot`** — пряма інструкція розв'язати задачу та вивести відповідь, жодних уточнень, пояснень і тд.
* **`few_shot`** (`max_new_tokens=160`) — injection кількох прикладів розв'язання у промпті.
* **`cot` (Chain-of-Thought, `max_new_tokens=400`)** — промпт надати пояснення до розв'язання.

Конфігурація моделей:

```python
MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
}
```

Приклад завантаження моделі у 4-бітному режимі:

```python
model, tokenizer = FastModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=2048,
    load_in_4bit=True,
    load_in_8bit=False,
    full_finetuning=False,
)
```

Приклади prompt-стратегій:

```python
def zero_shot_prompt(row):
    return (
        "Розв'яжи задачу з математики для 5 класу. "
        "Напиши лише число.\n\n"
        f"Задача: {row.statement}"
    )


def cot_prompt(row):
    return (
        "Розв'яжи задачу з математики для 5 класу. "
        "Міркуй крок за кроком, а в кінці напиши "
        "Відповідь: <число>.\n\n"
        f"Задача: {row.statement}"
    )
```

### Результати (Validation Accuracy, $N = 300$)

* **Найкращий результат серед промптів:** `google/gemma-3-4b-it` зі стратегією **`cot`** показала точність **`0.767`** (**230 / 300** правильних відповідей).
* **Аналіз:**
  * `cot` мав значно кращий performance, порівняно з `zero_shot` та `few_shot` на обох моделях, оскільки багатокрокові текстові задачі 5 класу потребують проміжних обчислень перед обчисленням остаточного результату.
  * `few_shot` допомагав у дотриманні формату порівняно з `zero_shot`, проте при обмеженні `max_new_tokens=160` моделям часто не вистачало цієї кількості токенів.
  * `google/gemma-3-4b-it` виявилася стабільнішою за `MamayLM-Gemma-3-4B-IT-v1.0` у форматуванні відповіді та точності обрахунків на валідаційному сеті, тому саме її було обрано базовою моделлю для подальшого fine-tuning.

### Помилки моделей та як я їх виправляв

1. **Порушення формату фінальної відповіді:** моделі додавали зайвий текст, крапки в кінці, одиниці вимірювання (наприклад, `15 см` замість `15`) або форматували дроби з пробілами (`3 / 4` замість `3/4`).

   * *Solution:* У промпт я додавав вимогу завершувати рядок-розв'язок `Відповідь: <значення>`, а в постпроцесингу (`extract_answer`) я використовував регулярні вирази для витягування останнього значення після `Відповідь:`, очищення від символів форматування (`*`, `` ` ``, `.`) та нормалізації пробілів у дробах (`\s*/\s*` $\rightarrow$ `/`).

Код постпроцесингу:

```python
def extract_answer(text):
    matches = re.findall(
        r"Відповідь\s*:\s*([^\n]+)",
        text
    )

    if matches:
        answer = matches[-1].strip()
        answer = answer.strip("*` .")
        answer = re.sub(
            r"\s*/\s*",
            "/",
            answer
        )
        return answer

    numbers = re.findall(
        r"-?\d+(?:\.\d+)?(?:/\d+)?",
        text
    )

    return numbers[-1] if numbers else "0"
```

2. **Часте переривання генерації відповіді через нестачу токенів :** при `max_new_tokens=160` (`few_shot`) довгі задачі обривалися до появи `Відповідь:`.

   * *Solution:* Збільшив ліміт генерації до `max_new_tokens=400` для `cot` (та `300` для SFT-інференсу).

3. **Арифметичні та логічні помилки в багатокрокових задачах:** у `zero_shot` модель намагалася вгадати відповідь одразу, пропускаючи проміжні дії .

   * *Solution:* Спочатку я оцінів використання стратегії `cot`. Після оцінки prompt-стратегій я виконав QLoRA fine-tuning на прикладах із розміткою `steps` та `answer`, де модель навчалася генерувати структуру `Кроки: <steps>` перед `Відповідь: <answer>`.

---

## 3. Fine-tuning (QLoRA)

### Дані

- Я використовуав тренувальний датасет змагання `train.csv`.
- Загальний датасет я розбив на:
  * **Train:** **`1 226` прикладів**
  * **Validation:** **`300` прикладів**

- Розбиття:

```python
train_data, validation_data = train_test_split(
    train,
    test_size=300,
    stratify=train["skill"],
    random_state=42
)
```

- Цільова послідовність:

```python
def create_target(row):
    return (
        f"Кроки: {row.steps}\n"
        f"Відповідь: {row.answer}"
    )
```

- Таким чином модель навчалася генерувати структуру:

```
Кроки: <steps>
Відповідь: <answer>
```

- Я перевірив відсутність пропусків у полях (`statement`), кроків (`steps`) та відповіді (`answer`), а також унікальність `id` між `train` та `val`, щоб уникнути витоку даних.

---

### Базова модель та гіперпараметри

* **Базова модель:** `google/gemma-3-4b-it` (завантажена в 4-бітному режимі через `Unsloth` `FastModel`).

- Завантаження базової моделі:

```python
BASE_MODEL = "google/gemma-3-4b-it"

model, tokenizer = FastModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=512,
    load_in_4bit=True,
    load_in_8bit=False,
    full_finetuning=False,
)
```

* **Метод донавчання:** **4-bit QLoRA** (PEFT / Safetensors), артефакт збережено на Hugging Face: `Cossack223/uk-math5-lora-gemma`.

- QLoRA конфігурація:

```python
model = FastModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0,
)
```

* **Ключові гіперпараметри:**

  * LoRA rank: `r = 16`
  * LoRA alpha: `alpha = 16`
  * Learning rate: `lr = 0.0002` ($2 \times 10^{-4}$)
  * Кількість епох: `2`
  * Ефективний розмір батчу: `batch_size = 16`

- Фактична конфігурація batch size:

```python
per_device_train_batch_size = 8
gradient_accumulation_steps = 2
```

Отже: 8 × 2 = 16

  * Точність обчислень:

`Обчислення виконувалися у змішаному режимі через Unsloth/4-bit QLoRA; trainable параметри LoRA переводилися у float32`

  * Максимальна довжина контексту:

Для training використовувалося:

```python
max_seq_length = 512
```

Під час inference використовувалося:

```python
max_seq_length = 2048
```

---

### Навчання моделі

Основні параметри Trainer:

```python
training_arguments = {
    "learning_rate": 2e-4,
    "num_train_epochs": 2,
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 2,
}
```

Після навчання було збережено LoRA adapter:

```python
model.save_pretrained(
    "uk-math5-lora-gemma"
)
```

---

### Інференс після fine-tuning

Для використання навченої моделі завантажувався базовий Gemma та LoRA адаптер:

```python
from peft import PeftModel

ADAPTER_ID = "Cossack223/uk-math5-lora-gemma"

model = PeftModel.from_pretrained(
    model,
    ADAPTER_ID
)

FastModel.for_inference(model)
```

Prompt для inference:

```python
def build_prompt(row):
    skill = row.get(
        "skill_title",
        row.get("skill", "")
    )

    statement = row["statement"]

    return (
        "Розв'яжи задачу з математики для 5 класу. "
        "Напиши короткі кроки розв'язання, "
        "а в кінці вкажи відповідь у форматі "
        "'Відповідь: <значення>'.\n"
        f"Тема: {skill}\n"
        f"Задача: {statement}\n"
    )
```

Генерація відповідей:

```python
outputs = model.generate(
    **inputs,
    max_new_tokens=300,
    do_sample=False,
    pad_token_id=tokenizer.pad_token_id,
    eos_token_id=tokenizer.eos_token_id,
)
```

---

### Результати

* **Найкращий промптинг (`google/gemma-3-4b-it`, `cot`):** **`0.767`** (`230 / 300`)
* **Fine-tuned модель (`Cossack223/uk-math5-lora-gemma`):** **`0.900`** (`270 / 300`)
* **Різниця:** **`+0.133` (+13.3 відсотки)**, або **+17.4% відносного приросту** точності; кількість помилок на валідації зменшилася з `70` до `30`.

---

## 4. Висновок

### Що спрацювало найкраще

1. **QLoRA Fine-tuning на покрокових розв'язаннях (`+13.3%` до точності — найбільший приріст у роботі):**

Навчання моделі на такій стратегії:

```
steps + Відповідь: <answer>
```

з `1 226` прикладами допомогло моделі навчитись стабільно та правильно розв'язувати завдання.

2. **Chain-of-Thought (`cot`) на етапі промптингу:**

Така стратегія промптингу (`max_new_tokens=400`) дала стрибок точності до `0.767` порівняно з простою відповіддю (`zero_shot`).

3. **4-бітна квантизація через Unsloth + батчевий інференс (`BATCH_SIZE=32`):**

Допомогло вкластися в обмеження пам'яті Kaggle T4 (16 ГБ VRAM), навчити модель та згенерувати передбачення для всіх `3 561` тестових задач у межах одного сеансу.

---

### Що погано спрацювало

1. **`zero_shot` промптинг:**

Без проміжних кроків модель намагається видати відповідь за один прохід, через що робить грубі арифметичні помилки у задачах на 2–3 дії.

2. **`few_shot` з малим лімітом токенів (`max_new_tokens=160`):**

Довгий промпт з жорстким обмеженням на кількість токенів призводив до обрізання відповіді на складніших задачах.

### Який експеримент дав найбільш вагомий результат

Найбільш вагомий результат дав:

* **QLoRA fine-tuning моделі `google/gemma-3-4b-it`**

Конфігурація:

```python
{
    "model": "google/gemma-3-4b-it",
    "method": "4-bit QLoRA",
    "lora_r": 16,
    "lora_alpha": 16,
    "learning_rate": 2e-4,
    "epochs": 2,
    "effective_batch_size": 16
}
```

Навчання виконувалося на `1 226` прикладах з цільовою структурою:

```
Кроки: <steps>
Відповідь: <answer>
```

Це дозволило підняти валідаційну точність із:

```
0.767
```

для найкращого prompting-підходу (`CoT`)

до:

```
0.900
```

для fine-tuned моделі.

Таким чином отримано:

```
+0.133
```

або:

```
+13.3 percentage points
```

приросту accuracy.

---

## Фінальний inference pipeline

Після навчання модель використовувалась для генерації відповідей на тестовій вибірці:

```python
BATCH_SIZE = 32

prompts = [
    build_prompt(row)
    for _, row in test.iterrows()
]

predictions = []

for start in range(0, len(prompts), BATCH_SIZE):

    batch_prompts = prompts[
        start:start+BATCH_SIZE
    ]

    inputs = tokenizer(
        batch_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1536,
    ).to(model.device)

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
        )

    for output in outputs:

        decoded = tokenizer.decode(
            output,
            skip_special_tokens=True
        )

        predictions.append(
            extract_answer(decoded)
        )
```

Фінальний файл submission:

```python
submission = sample[["id"]].copy()

submission["answer"] = (
    submission["id"]
    .map(
        dict(zip(test["id"], predictions))
    )
    .fillna("0")
)

submission.to_csv(
    "submission.csv",
    index=False
)
```

---

# Загальний висновок

У роботі було порівняно два підходи:

1. **Prompt engineering**
   - zero-shot;
   - few-shot;
   - Chain-of-Thought.

2. **Parameter-efficient fine-tuning**
   - 4-bit QLoRA;
   - навчання на прикладах з покроковими розв'язаннями.

Найкращий prompting-підхід:

```
Gemma-3-4B-IT + CoT
Accuracy = 0.767
```

Найкращий загальний результат:

```
Gemma-3-4B-IT + QLoRA fine-tuning
Accuracy = 0.900
```


Для задач з математики початкової школи простого prompting недостатньо. Навчання моделі на структурованих прикладах із проміжними кроками (`steps`) дозволило моделі краще відтворювати процедуру розв'язання та суттєво зменшити кількість арифметичних і логічних помилок.
