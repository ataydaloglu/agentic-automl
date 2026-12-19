# Your data for the demo

Put one CSV file in this folder and run:

    python scripts\demo.py --csv my_data --budget 5

The last column is the target unless you pass --target NAME. The task (classification or regression) is
guessed from the target unless you pass --task. CSV files here are not committed to git.

Examples (from scikit-learn, no download needed):

    python scripts\demo.py --csv my_data\examples\breast_cancer.csv --budget 5   # classification: diagnosis
    python scripts\demo.py --csv my_data\examples\diabetes.csv --budget 5        # regression: disease_progression
