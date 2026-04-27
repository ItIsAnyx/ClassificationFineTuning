import time
import torch
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
import evaluate
from collections import Counter
import random
import numpy as np

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
dataset = load_dataset("imdb")

train_dataset = dataset["train"].shuffle(seed=42).select(range(2000))
eval_dataset = dataset["test"].shuffle(seed=42).select(range(500))

print("Train labels:", Counter(train_dataset["label"]))
print("Eval labels:", Counter(eval_dataset["label"]))

f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=1)
    return f1_metric.compute(predictions=preds, references=labels, average="binary")

models = ["albert-base-v2", "distilbert-base-uncased", "roberta-base"]
results = []

# Эксперименты
for model_name in models:
    print(f"\n=== Обучение: {model_name} ===")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(example):
        return tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=256
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2
    )

    train_ds = train_dataset.map(tokenize, batched=True, remove_columns=["text"])
    eval_ds = eval_dataset.map(tokenize, batched=True, remove_columns=["text"])

    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    eval_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    if "distilbert" in model_name:
        target_modules = ["q_lin", "v_lin"]
    elif "roberta" in model_name:
        target_modules = ["query", "key", "value"]
    elif "albert" in model_name:
        target_modules = ["query", "value"]

    lora_config = LoraConfig(
        r=8,
        lora_alpha=8,
        lora_dropout=0.1,
        bias="none",
        task_type="SEQ_CLS",
        target_modules=target_modules
    )

    model = get_peft_model(model, lora_config)

    training_args = TrainingArguments(
        output_dir=f"./results_{model_name}",
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=4,
        num_train_epochs=3,
        evaluation_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        fp16=True,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics,
    )

    torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    trainer.train()

    training_time = time.time() - start_time
    max_memory = torch.cuda.max_memory_allocated() / 1024**3

    model.print_trainable_parameters()

    eval_metrics = trainer.evaluate()

    results.append({
        "model": model_name,
        "f1": eval_metrics.get("eval_f1"),
        "loss": eval_metrics.get("eval_loss"),
        "time_sec": training_time,
        "gpu_memory_gb": max_memory
    })

df = pd.DataFrame(results)
df.to_csv("results.csv", index=False)

print("\n=== Итоги ===")
print(df)