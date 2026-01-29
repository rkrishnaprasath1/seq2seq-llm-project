from transformers import pipeline

def main():
    generator = pipeline(
        "text-generation",
        model="gpt2"
    )

    prompt = "Write a Python function to check if a number is Even."

    output = generator(
        prompt,
        max_length=120,
        num_return_sequences=1
    )

    print("--- Prompt ---")
    print(prompt)
    print("\n--- Generated Code ---")
    print(output[0]["generated_text"])


if __name__ == "__main__":
    main()

