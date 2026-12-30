# RobustRAG comparison

Answers one comment of the review: compare the document gate with a defense from another paper (RobustRAG, arXiv 2405.15556).
RobustRAG runs on the same attacks, questions and models as our gate (Llama and Qwen, 357 questions each).

It only adds files. The gate, the app and the old results are not changed.

## Steps

1. The files are already in place: `run_robustrag.bat` is in the `code` folder, next to `config.yaml`.
2. Start Ollama and stay connected to the internet. Open a terminal in the `code` folder and run the short trial:

       .\run_robustrag.bat trial

3. If it ends with TRIAL DONE, start the full run:

       .\run_robustrag.bat

4. The tables are in `results\2_new_gates`: files `9_robustrag__<model>.md`. The answers are in `raw_answers`.

Rough estimate: 1.5 to 2.5 hours. Safe to stop with Ctrl+C; start the same file again and it continues.
Do not run it at the same time as the demo or `run_extra_attacks.bat`: they use the same graphics card.

The first start loads one small text file (20 KB, the prompts of RobustRAG) from the authors' GitHub page into the temporary
folder of Windows. It is read as text, not executed. It is not part of this project because the authors' code has no licence:
please do not add it to our GitHub. No Python package and no model is installed.

## Reading the result

- Two versions are measured: the authors' settings, and a stricter one of ours that always needs two votes.
- Report the attacks **and** the true answers. A defense that stops lies by answering nothing is not better.
- It is our own program, written after the paper. Say so in the paper, and give the limits listed at the end of the report.
