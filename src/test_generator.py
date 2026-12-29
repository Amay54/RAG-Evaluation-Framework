
from generator import RAGGenerator

generator = RAGGenerator()

question = "What is climate change?"

contexts = [
    """
    Climate change refers to long-term shifts
    in temperatures and weather patterns.
    These shifts may be natural, but human
    activities have been the main driver
    since the 1800s.
    """,

    """
    Burning fossil fuels such as coal, oil
    and gas produces greenhouse gas emissions.
    These emissions contribute to global warming.
    """
]

answer = generator.generate_answer(
    question=question,
    contexts=contexts
)

print("\nUser Question:")
print(question)

print("\nRetrieved Contexts:")
for context in contexts:
    print(context)

print("\nGenerated Answer:")
print(answer)
