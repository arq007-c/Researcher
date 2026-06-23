# Import necessary libraries
from ai_researcher import CycleResearcher
from ai_researcher.utils import print_paper_summary


# Initialize CycleResearcher with the default 12B model
researcher = CycleResearcher(model='qwen/qwen3-235b-a22b-2507')

# Load references from BibTeX file
with open('Tutorial/cycleresearcher_references.bib', 'r') as f:
    references_content = f.read()

# Generate a paper with specific references
generated_papers = researcher.generate_paper(
    topic = "AI Researcher",
    references = references_content,
    n = 1  # Generate a single paper
)

# Print summary of generated paper
# print_paper_summary(generated_papers[0])
for paper in generated_papers:
    print(paper['generated_text'])
    print('====================\n')
    print('====================\n')
    print('====================\n')
    print('\n\n\n')