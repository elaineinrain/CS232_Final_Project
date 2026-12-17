"""
Build the dataset from start to end. Run it from the project folder. Every step can be stopped and started again.

python build_dataset/run_all.py            uses the saved data/cases_with_facts.csv
python build_dataset/run_all.py --facts    also downloads the facts again from Oyez (about 10 more hours)
"""
import os, subprocess, sys

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))        # all scripts read and write data/ in the project folder

steps = [["-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", "build_dataset/data_cleaning.ipynb"]]
if "--facts" in sys.argv:
    steps.append(["build_dataset/fetch_facts.py", "--all"])
steps += [["build_dataset/match_archive.py"], ["build_dataset/prefetch_briefs.py", "--all"],
          ["build_dataset/extract_citations.py", "--all"], ["build_dataset/merge_metadata.py"]]

# run the steps one after the other, and stop at the first one that fails
for step in steps:
    print("\n=== python", " ".join(step), flush=True)
    if subprocess.run([sys.executable, *step]).returncode:
        sys.exit("This step failed. Fix the problem above, then run the script again.")
