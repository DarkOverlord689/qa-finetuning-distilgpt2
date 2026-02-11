import json

input_file = "xquad.es.json"
output_file = "qa_dataset.json"

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

qa_pairs = []

for article in data["data"]:
    for paragraph in article["paragraphs"]:
        context = paragraph["context"]

        for qa in paragraph["qas"]:
            question = qa["question"]

            if qa["answers"]:
                answer = qa["answers"][0]["text"]

                text = f"""### Context:
{context}

### preguntas:
{question}

### Respuestas:
{answer}
"""
                qa_pairs.append({"text": text})

print(f"Total pares QA generados: {len(qa_pairs)}")

with open(output_file, "w", encoding="utf-8") as out:
    json.dump(qa_pairs, out, ensure_ascii=False, indent=2)

print("Archivo qa_dataset.json creado ")
