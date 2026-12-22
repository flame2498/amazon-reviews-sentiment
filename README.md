# Amazon review sentiment analysis

A Streamlit app classifies food reviews as **negative, neutral or positive**. I compared six classifiers with bag-of-words and TF-IDF features, then selected a linear SVM using macro F1.

[Explore the app](app.py) · [Data preparation](EDA%20and%20Feature%20Engineering.ipynb) · [Model evaluation](Model_Building%20and%20Evaluation.ipynb) · [Project brief](Sentiment%20Analysis%20on%20Amazon%20Reviews.pdf)

## Why the highest accuracy did not win

Nearly 78% of the sample was positive. A classifier that always predicted positive would look reasonably accurate while missing every negative and neutral review. Macro F1 gives each sentiment equal weight.

| Model | Features | Accuracy | Macro F1 |
| --- | --- | ---: | ---: |
| **Linear SVM** | **TF-IDF** | **82.66%** | **0.6286** |
| Logistic regression, tuned | TF-IDF | 77.63% | 0.6186 |
| Logistic regression | TF-IDF | 77.88% | 0.6163 |
| Naive Bayes | Bag of words | 80.40% | 0.6148 |
| Random forest | Bag of words | 83.52% | 0.5740 |

These are selected rows from the [evaluation notebook](Model_Building%20and%20Evaluation.ipynb). The linear SVM correctly classified **9,919 of 12,000** test reviews. Its recall on neutral reviews was 33%, compared with 13% for the most accurate random forest. Mixed feedback remains the hardest case.

## Transformer comparison

[The comparison script](compare_transformer.py) trains a compact Transformer encoder from scratch alongside the notebook’s linear SVM. Both use the same stratified rows, seed and labels. Each builds its vocabulary from training data alone. The Transformer uses word and position embeddings, three attention heads and masked average pooling over up to 96 tokens. Longer reviews may lose useful context.

After generating `cleaned_reviews.csv` as described below, use a separate Python 3.12 environment for the experiment.

```bash
python3 -m venv .experiment
source .experiment/bin/activate
python -m pip install -r requirements-transformer.txt
python -m unittest test_transformer -v
python compare_transformer.py --limit 60000 --epochs 4
```

Compare macro F1 and recall for each class in the JSON output. The [offline tests](test_transformer.py) train both models on synthetic examples to verify the code path. A full Transformer score on the Amazon data is still pending. The results above come from the original notebook, and the app continues to use the saved SVM.

## Try the app

The [trained model and vectorizer](best_model.joblib) are included. Use Python 3.11 or 3.12.

```bash
git clone https://github.com/flame2498/amazon-reviews-sentiment.git
cd amazon-reviews-sentiment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [the local app](http://localhost:8501) and try a preset or enter your own review. Compare “I recommend this coffee” with “I would not recommend this coffee” to see how negation changes the input.

The app converts SVM margins to relative scores and uses them to estimate a star rating. The model was trained on three sentiment labels. The displayed percentages are uncalibrated, and the stars are a heuristic.

The first run attempts to download NLTK resources. The app shows a notice if it needs basic text cleaning or a keyword fallback. Check the status after a prediction to confirm the saved model loaded.

## Reproduce the notebooks

1. Place `Reviews.csv` from the Amazon Fine Food Reviews dataset in the repository root. The raw and cleaned CSV files are separate from the app and are excluded from the repository.
2. Install JupyterLab with `python -m pip install jupyterlab`, then run `jupyter lab` in the project root.
3. Run [EDA and Feature Engineering](EDA%20and%20Feature%20Engineering.ipynb). It cleans 568,454 raw reviews, removes duplicate and invalid records, preserves negations and writes 393,883 rows to `cleaned_reviews.csv`.
4. Run [Model Building and Evaluation](Model_Building%20and%20Evaluation.ipynb). It selects a stratified sample of 60,000 reviews, uses 48,000 for training and 12,000 for testing, and exports `best_model.joblib`.

The notebook limits the vocabulary to 5,000 unigrams and bigrams. It compares naive Bayes, logistic regression, linear SVM, decision tree, random forest and KNN. The logistic regression search uses three-fold cross-validation. The same test set was used to compare candidates, so a separate evaluation would be needed for an independent estimate.

Built as part of the Innomatics Research Labs NLP assessment.

---

[Charan Teja Siliveru](https://github.com/flame2498) · [Project portfolio](https://github.com/flame2498/flame2498#readme)
