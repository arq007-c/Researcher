import os
from ai_researcher.utils import get_paper_from_generated_text
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class CycleResearcher:
    """
    A class for generating research papers using OpenRouter-hosted models.
    """

    def __init__(self, model="openai/gpt-oss-20b:free"):
        """
        Initialize the CycleResearcher.

        Args:
            model (str): OpenRouter model identifier to use for generation.
        """
        self.model = model
        self.client = OpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url=os.environ["OPENROUTER_API_BASE"],
        )


    def generate_paper(self, topic=None, references=None, max_tokens=19000, n=1):
        """
        Generate a research paper on the given topic.

        Args:
            topic (str): Research paper topic
            references (str, optional): BibTeX context
            max_tokens (int, optional): Maximum number of tokens to generate
            n (int): Number of papers to generate

        Returns:
            list[dict]: Generated papers with various components
        """
        system_prompt = (
            "You are a research assistant AI tasked with generating a scientific paper based on provided literature. "
            "Follow these steps:\n\n"
            "1. Analyze the given References. \n"
            "2. Identify gaps in existing research to establish the motivation for a new study.\n"
            "3. Propose a main idea for a new research work.\n"
            "4. Write the paper's main content in LaTeX format, including:\n"
            "   - Title\n   - Abstract\n   - Introduction\n   - Related Work\n   - Methods/\n"
            "5. Generate experimental setup details in JSON format to guide researchers.\n"
            "6. After receiving experimental results in JSON format, analyze them.\n"
            "7. Complete the paper by writing:\n"
            "   - Results\n   - Discussion\n   - Conclusion\n   - Contributions\n\n"
            "Ensure all content is original, academically rigorous, and follows standard scientific writing conventions."
        )

        user_prompt = ""
        if topic is not None:
            user_prompt = f"Generate a research paper on the topic: {topic}\n\n"
        if references is not None:
            user_prompt += references + "\n\n"
        user_prompt += (
            "The above content represents the relevant literature in this field. "
            "Please analyze it and provide the motivation and main idea. "
            "Then, provide the Title, Abstract, Introduction, Related Work, and Methods sections in LaTeX format."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        papers = []
        for _ in range(n):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.4,
                top_p=0.95,
                max_tokens=max_tokens,
                stop=[r"\clearpage", r"\clear", "clearpage"],
            )
            generated_text = response.choices[0].message.content
            papers.append(get_paper_from_generated_text(generated_text))
        return papers