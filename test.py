# Import necessary libraries
from ai_researcher import CycleResearcher
from ai_researcher.utils import print_paper_summary


def test(topic, references_file, model='qwen/qwen3-235b-a22b-2507'):
    # Initialize CycleResearcher with the default 12B model
    researcher = CycleResearcher(model=model)

    # Load references from BibTeX file
    with open(references_file, 'r') as f:
        references_content = f.read()

    # Generate a paper with specific references
    generated_papers = researcher.generate_paper(
        topic = topic,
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

if __name__ == '__main__':
    test(
        topic="in-distribution and out-of-distribution performance correlation",
        references_file='on-the-line.bib'
    )