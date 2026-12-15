"""
Run the whole project from start to end. Every step can be stopped and started again.

python run_all.py            uses the saved data/cases_with_facts.csv
python run_all.py --facts    also downloads the facts again from Oyez (about 10 more hours)
"""
import subprocess, sys

steps = [["-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", "data/data_cleaning.ipynb"]]
if "--facts" in sys.argv:
    steps.append(["fetch_facts.py", "--all"])
steps += [["match_archive.py"], ["prefetch_briefs.py", "--all"], ["extract_citations.py", "--all"],
          ["merge_metadata.py"]]

for step in steps:
    print("\n=== python", " ".join(step), flush=True)
    if subprocess.run([sys.executable, *step]).returncode:
        sys.exit("This step failed. Fix the problem above, then run the script again.")
