from transformers import BartForConditionalGeneration, BartTokenizer

def main():
    model_name = "facebook/bart-large-cnn"

    tokenizer = BartTokenizer.from_pretrained(model_name)
    model = BartForConditionalGeneration.from_pretrained(model_name)

    text = """
    Large Language Models have shown remarkable performance in natural
    language processing tasks such as summarization, translation, and
    text generation. These models are trained on massive datasets and
    use transformer architectures.
    """

    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=1024,
        truncation=True
    )

    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=80,
        min_length=30,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True
    )

    summary = tokenizer.decode(
        summary_ids[0], skip_special_tokens=True
    )

    print("[Original Text]")
    print(text.strip())
    print("\n[Summary]")
    print(summary)


if __name__ == "__main__":
    main()

