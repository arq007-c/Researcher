import os
import shutil
from datetime import datetime
from ai_researcher import CycleResearcher


def test(topic, references_file, n_papers=1, model="qwen/qwen3-235b-a22b-2507"):
    researcher = CycleResearcher(model=model)

    with open(references_file, "r") as f:
        references_content = f.read()

    generated_papers = researcher.generate_paper(
        topic=topic,
        references=references_content,
        n=n_papers,
    )

    timestamp = datetime.now().strftime("%Y-%m-%d - %H:%M:%S.%f")
    out_dir = os.path.join("output", timestamp)
    os.makedirs(out_dir)

    with open(os.path.join(out_dir, "topic.txt"), "w") as f:
        f.write(topic)

    with open(os.path.join(out_dir, "model.txt"), "w") as f:
        f.write(model)

    shutil.copy(references_file, os.path.join(out_dir, os.path.basename(references_file)))

    for i, paper in enumerate(generated_papers, start=1):
        content = paper.get("latex") or paper.get("generated_text", "")
        ext = ".tex" if paper.get("latex") else ".txt"
        with open(os.path.join(out_dir, f"paper_{i}{ext}"), "w") as f:
            f.write(content)

    print(f"Saved {len(generated_papers)} paper(s) to {out_dir}")


if __name__ == "__main__":
    test(
        topic="in-distribution and out-of-distribution performance correlation",
        references_file="on-the-line.bib",
    )
