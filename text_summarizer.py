from transformers import pipeline

# Load summarization pipeline
summarizer = pipeline("summarization", model="t5-small")

# Input text
text = """
India's disease landscape is a mix of communicable and non-communicable illnesses. Historically, the country has struggled with infectious diseases like tuberculosis, a major cause of death, and vector-borne diseases such as malaria and dengue, which are endemic in many regions, especially during monsoon seasons. Water-borne diseases like typhoid and cholera also remain a concern in areas with poor sanitation. However, in recent decades, there has been a significant rise in non-communicable diseases (NCDs). Diseases like cardiovascular diseases, diabetes, and various cancers are now the leading causes of death, driven by lifestyle changes, including urbanization, sedentary habits, and unhealthy diets. This shift has created a dual burden on the public health system, which must manage both persistent infectious threats and the rapidly growing epidemic of chronic, lifestyle-related diseases.
"""

# Summarize
summary = summarizer(text, max_length=50, min_length=20, do_sample=False)

print("Original Text:\n", text)
print("\nSummary:\n", summary[0]['summary_text'])
