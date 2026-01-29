from transformers import MarianMTModel, MarianTokenizer

def main():
    model_name = "Helsinki-NLP/opus-mt-en-es"

    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)

    text = "Machine learning is transforming the world."

    inputs = tokenizer(text, return_tensors="pt", padding=True)
    translated = model.generate(**inputs)

    translated_text = tokenizer.batch_decode(
        translated, skip_special_tokens=True
    )

    print("English:", text)
    print("Spanish:", translated_text[0])


if __name__ == "__main__":
    main()

