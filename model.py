import torch
import pandas as pd
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, pipeline
from sklearn.metrics import accuracy_score, f1_score

dataset = load_dataset("tweet_eval", "hate")
print(dataset, "\n")
print(f"Training size: {len(dataset['train'])}\n")
print(f"Validation size: {len(dataset['test'])}\n")
print(f"Example toxic tweet: \n{dataset['train'][0]}\n")

model_name = 'bert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

print(model.num_parameters())

print("How bert sees the data\n")
tweet = dataset['train'][0]['text']
tokenized = tokenizer(tweet)
print(tokenized['input_ids'], "\n")

print("Converting to tokens\n")
tokens = tokenizer.convert_ids_to_tokens(tokenized['input_ids'])
print(tokens[:30], "\n")

print("Tokenizing all tweets......\n")
def tokenize_function(data):
	return tokenizer(data['text'], truncation=True, padding='max_length', max_length=512)

tokenized_dataset = dataset.map(tokenize_function, batched=True)

tokenized_dataset = tokenized_dataset.remove_columns(["text"])
tokenized_dataset = tokenized_dataset.rename_column('label', 'labels')
tokenized_dataset.set_format("torch")

small_train_dataset = tokenized_dataset['train'].shuffle(seed=42).select(range(5000))
small_eval_dataset = tokenized_dataset['test'].shuffle(seed=42).select(range(1000))

print(f"Training examples: {len(small_train_dataset)}\n")
print(f"Validating examples: {len(small_eval_dataset)}\n")
print("Ready for training\n")

def compute_metrics(eval_pred):
	logits, labels = eval_pred
	predictions = np.argmax(logits, axis=-1)
	accuracy = accuracy_score(labels, predictions)
	f1 = f1_score(labels, predictions, average='binary')
	return {"accuracy": accuracy, "f1": f1}

training_args = TrainingArguments(
	output_dir="./bert-tweet-model",
	num_train_epochs=3,
	per_device_train_batch_size=16,
	per_device_eval_batch_size=16,
	eval_strategy='epoch',
	save_strategy='epoch',
	load_best_model_at_end=True,
	metric_for_best_model='f1',
	logging_steps=50,
	report_to='none'
)

trainer = Trainer(
	model=model,
	args=training_args,
	train_dataset=small_train_dataset,
	eval_dataset=small_eval_dataset,
	compute_metrics=compute_metrics
)

print("Starting training....")
trainer.train()

trainer.save_model("./my_toxic_bert")
tokenizer.save_pretrained("./my_toxic_bert")
print("Model saved! I now own a fine-tuned BERT for toxic detection\n")

classifier = pipeline(
	"text-classification",
	model='./my_toxic_bert',
	tokenizer="./my_toxic_bert"
)

tweets = [
    "I love you all ❤️",
    "You're a wonderful person",
    "go kill yourself you worthless piece of shit",
    "Women belong in the kitchen",
    "Have a great day!",
    "fucking idiot moron"
]

print("My fine-tuned BERT says:\n")
for tweet in tweets:
	result = classifier(tweet)[0]
	label = "TOXIC" if result['label'] == 'LABEL_1' else "NOT TOXIC"
	score = result['score']
	print(f"Tweet: {text[:60]}....\n")
	print(f"→ {label} (confidence: {score:.4f})\n")
