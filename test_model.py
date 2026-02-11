from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_path = "./fine_tuned_model"

print("Cargando modelo fine-tuned...")
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)


def normalize_question(q):
    q = q.strip().lower()

    # Capitaliza primera letra
    q = q.capitalize()

    # Agrega signos si no existen
    if not q.startswith("¿"):
        q = "¿" + q
    if not q.endswith("?"):
        q = q + "?"

    return q


def ask(question):
    question = normalize_question(question)

    input_text = f"Pregunta: {question}\nRespuesta:"
    inputs = tokenizer(input_text, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_length=120,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\n Respuesta del modelo:\n")
    print(response)
    print("\n" + "-"*60 + "\n")


print("Modelo listo. Escribe tu pregunta (o 'salir'):\n")

while True:
    pregunta = input("Tu pregunta: ")

    if pregunta.lower() == "salir":
        print("Fin de la prueba.")
        break

    ask(pregunta)
