# Video plan and script (English, about 6 minutes)

No slides: the screen shows a terminal, the report PDF and its figures. The spoken text is under **Say**; what
is on screen is under **Screen**. Times are approximate.

## Before recording

- Ollama is running and the model is pulled (`ollama list` shows `qwen3:4b-instruct`).
- Open a PowerShell window in the project folder and activate the environment:
  ```
  cd C:\Users\DELL\Desktop\agentic-automl
  .venv\Scripts\activate
  ```
- Run the demo command once before recording. This loads the model into memory, so the run in the video
  is fast (about a minute with budget 5).
- Have `report\report.pdf` open, and `results\figures` open in Explorer.
- Make the terminal font large enough to read.

---

## 1. Introduction and problem (0:00 to 0:45)

**Screen:** title page of the report.

**Say:**
"Hi, in this project I built an LLM-based agent for AutoML on tabular data. AutoML means automatically choosing
and tuning a machine learning model for a dataset. Normally this is done with search methods such as random
search. Here, a language model does the search instead. It works like a data scientist: it picks a model, trains
it, looks at the result and decides what to try next. It has a fixed budget of training runs. The language model
is small and runs locally on my laptop: Qwen3 with 4 billion parameters, served with Ollama."

## 2. How the agent works (0:45 to 2:00)

**Screen:** report Section 2: the feedback loop diagram (Figure 1), then the system prompt box and the worked-example table.

**Say:**
"The agent gets a short summary of the data: the number of rows, the feature types, missing values and so on.
It never sees the name of the dataset or the real column names. Columns are renamed f0, f1 and so on, so it
cannot recognize a public dataset.

It has two tools. `train_model` trains a model with chosen hyperparameters using 5-fold cross-validation and
returns the validation score, the training score and the gap between them. `finish` picks the final run, which
is then scored once on a held-out test set. Every call must be valid JSON and gives a one-sentence reason.

The agent can choose from seven models: a linear model, k-nearest neighbours, SVM, random forest, extra trees,
histogram gradient boosting and XGBoost. One rule turned out to be very important: the first run of every model
uses its default settings. This stops a bad first guess from ruling out a good model.

To score the agent, I train all seven models with default settings once. That is the reference. The agent's final
model is compared with the best of these, on validation and on test."

## 3. Live demo (2:00 to 3:30)

**Screen:** terminal.

**Run:** put a CSV file in the `my_data` folder (for example, copy `my_data\examples\diabetes.csv` there), then:
```
python scripts\demo.py --csv my_data --budget 5
```
With budget 5 this takes about a minute.

**Say while it runs:**
"I put a CSV file in this folder, and the agent works on it directly. I don't tell it the target or the task.
It takes the last column as the target and sees that it is a regression problem. It also prints this choice.
The agent gets 5 training runs. Each line here is one decision: the model it chose, the validation score, and
the reason it gives."

(Alternative with a registered dataset and a new point:
`python scripts\demo.py --dataset concrete_strength --budget 5 --row "cement=350,water=170,age=28"`)

**Point at, when it finishes:**
- The final model the agent chose and its test score: R², with the error in the target's own units (MAE, RMSE).
- A few held-out test rows, with the prediction next to the true value.
- The prediction for a new point, if you gave one with `--row`.

**Say:**
"The model is saved, so it can be used again later to predict new data:"
```
python scripts\predict.py --model results\runs\<run>\model.joblib --csv my_data\diabetes.csv --out predictions.csv
```
(Copy the `<run>` folder name from the demo output.)

## 4. Results (3:30 to 5:30)

**Screen:** report figures (Section 4), one at a time.

**Figure: LLM size (report Figure 2).**
"First, model size matters. A 0.5 billion parameter model could not run the loop: after one to three trainings
it starts giving invalid answers. The 4 billion parameter model uses the whole budget with almost no invalid
answers."

**Figure: zero-shot vs. loop vs. random search (report Figure 3).**
"Second, the loop helps a lot at small budgets. If the model must answer in one shot, it picks XGBoost for every
dataset. That is a good guess, but not always right. With only three training runs, the loop reaches 0.93 of the
best reference score on the test set, against 0.70 for random search."

**Figure: full experiment, 10 datasets (Figure 10 / 11 in `results\figures`).**
"I repeated this on all ten datasets, with three seeds for the agent and five for random search. On ten datasets,
the one-shot answer reaches 0.85 on the test set. The agent loop reaches 0.94 with three runs, and random search
0.86. With ten runs the agent reaches 0.95 to 0.98, and random search stays at 0.86."
<!-- TODO: add the budget-20 numbers when the full run finishes. -->

**Figure: budget × method, feedback vs. no feedback (Figure 3 or 10).**
"A surprising result: an agent that never sees any scores, and just plans its runs, does as well as the agent with
feedback once the budget is large enough to try every model once. On ten datasets at budget 10, the two agents
were tied in 18 of 30 paired runs, and each won 6. The reason is that tuning beyond default settings gains very
little on these datasets. So most of the agent's value comes from knowing which models to try."

## 5. Limitations and conclusion (5:30 to 6:15)

**Screen:** report Discussion / Conclusion.

**Say:**
"There are limitations. The datasets are small, and one of them, Sonar, has only 42 test rows, so its test score
is noisy. I used only one 4B model. The reference uses default settings, so a harder benchmark could leave more
room for feedback to help.

To conclude: a small local LLM can work as an AutoML agent if the model is big enough and the system has simple
rules like defaults first. It beats one-shot answers and random search, especially when the budget is small.
Thank you."

---

## If something goes wrong during the demo

- **"Connection refused" or a long wait:** Ollama is not running. Start the Ollama app and run the command again.
- **The first call is slow:** the model is loading. This is why the warm-up run before recording helps.
- **Backup:** `results\runs\` keeps earlier runs. You can open an `episode.md` file there to show every step
  with its reason.
