from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")

print("Welcome to AI Text Summarizer!")
print("Type 'exit' to quit.\n")

while True:
    # Take user input
    text = input("Enter text to summarize: ")

    if text.lower() == "exit":
        print("Exiting Summarizer. Goodbye!")
        break

    # Prepare input for model
    inputs = tokenizer("summarize: " + text, return_tensors="pt", truncation=True)

    # Generate summary using only max_length and min_length
    summary_ids = model.generate(inputs["input_ids"], max_length=50, min_length=20)
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    print("\nSummary:\n", summary, "\n")

