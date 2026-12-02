# Twitter Sentiment Analysis Using Machine Learning

3-class sentiment classification of tweets, comparing Logistic Regression, Linear SVM and MLP on TF-IDF, LSA-reduced and BERT-embedding features, tuned with stratified 5-fold cross-validation and grid search.

**Author:** Ognjen Stančević · **Code:** [`projekat.ipynb`](projekat.ipynb) · **Original report (Serbian):** [PDF](Analiza%20sentimenta%20Twitter%20komentara.pdf)

| Model | TF-IDF | LSA (reduced) |
|---|---|---|
| Logistic Regression | 0.8870 | 0.6691 |
| Linear SVM | 0.8697 | 0.6763 |
| **MLP** | **0.9746** | 0.9384 |
| BERT embeddings + MLP | 0.9452 (frozen `bert-base-uncased`) | |

---

## I. Introduction

Sentiment analysis is one of the most important areas of natural language processing (NLP). Its goal is to automatically recognize the emotional tone of text.

Automatically classifying the huge volume of content in which users express their views, opinions and emotions on all kinds of topics has wide practical use. Companies use it to monitor brand reputation, spot potential problems and analyze customer satisfaction through product reviews, social media comments and customer support. This lets them react faster to negative feedback and improve their products or services. Financial institutions use sentiment analysis to predict market movements by analyzing investor mood in news, reports and social media posts. In political and social contexts, the technique is used to analyze public opinion, track reactions to particular events or campaigns, and identify trends in public attitudes.

Processing this content by hand is practically impossible, which makes automated machine learning models an indispensable tool.

## II. Dataset

The dataset used in this work contains comments collected from Twitter, labeled with sentiment and with the entity each comment refers to. It is split into a training set and a validation set: the training set has 74,682 samples and the validation set has 1,000.

Each sample has four attributes: an ID, the entity name, the tweet text and the sentiment label. The sentiment label is the target variable. It originally had four classes:

- Positive
- Neutral
- Negative
- Irrelevant

The *Irrelevant* class was excluded from the analysis because it does not represent a meaningful sentiment and including it would make classification harder. This reduces the task to a three-class classification problem.

![Class distribution](images/class_distribution.png)

*Figure 1 – Class distribution*

## III. Data Quality Check and Preparation

### A. Quality check

Before applying the classification algorithms, the data quality was checked. The dataset contained samples with missing values in the text column, as well as empty and duplicated rows.

### B. Data preparation

The first step was removing samples of the *Irrelevant* class, followed by removing samples with missing or empty text and duplicated rows. This reduced the training set to 58,980 samples and the validation set to 828 samples.

The next step was text processing. Each tweet was lowercased, and URLs, user mentions (@mentions) and special characters were removed. To make the text processable, it was tokenized, stopwords were removed, and words were stemmed with the Porter Stemmer. This produced normalized tokens suitable for vectorization.

The target variable was encoded with *LabelEncoder*, converting the text sentiment labels into numeric form, which is a prerequisite for applying machine learning algorithms.

Text was vectorized with TF-IDF (Term Frequency–Inverse Document Frequency), which weights each token by its frequency in a document and its rarity across the whole corpus. This is a bag-of-words approach that ignores semantics and relationships between words, and produces a sparse, L2-normalized matrix.

## IV. Classifiers

Three algorithms were used for sentiment classification: logistic regression, support vector machine (SVM) and multilayer perceptron (MLP). Each was tested in two variants: in the original TF-IDF space and in a reduced-dimensionality space obtained with LSA. As an additional experiment, a pretrained BERT model was used purely as an embedding extractor, without fine-tuning.

All classifiers used stratified k-fold cross-validation with k = 5. The data is split into five equal parts; each part is used once for testing while the remaining four are used for training, and the process repeats five times. Cross-validation was also used for hyperparameter tuning with *GridSearchCV*, giving a reliable performance estimate and the choice of optimal parameters. The same TF-IDF vectorizer grid was used for all classifiers:

- `max_features`: maximum number of features. Values: [1500, 5000].
- `ngram_range`: range of n-grams considered, where n is the number of consecutive words treated as one feature. Values: [(1, 1), (1, 2)].

Accuracy was used as the evaluation metric, which is justified by the relatively balanced class distribution, reducing the risk of the metric being biased toward a dominant class.

### A. Logistic Regression

Logistic regression is a generalized linear regression model that, for a given input sample, predicts the probability that the sample belongs to a given class using a suitable nonlinear function of the input variables. Hyperparameter grid:

- `C`: inverse of regularization strength; smaller values mean stronger regularization. Values: [0.01, 0.1, 1, 10].
- `penalty`: type of regularization. L2 was used.
- `solver`: optimization algorithm. Values: (lbfgs, saga).
- `max_iter`: maximum number of iterations, set to 5000.

Best hyperparameters for the TF-IDF variant: **C = 10, penalty = 'l2', solver = 'saga', max_features = 5000, ngram_range = (1, 1)**. Evaluated on the validation set, the model achieved **accuracy 0.8870**.

### B. Support Vector Machine (SVM)

The Support Vector Machine finds the optimal decision boundary that maximally separates the classes in the data space. The linear variant (*LinearSVC*) was used, which suits the high-dimensional sparse matrices produced by TF-IDF.

Hyperparameter grid:

- `C`: regularization parameter, controlling the overall tolerance for classification errors. Values: [0.1, 1, 10].

After 5-fold cross-validation and tuning, the best hyperparameters were **C = 10, max_features = 5000, ngram_range = (1, 1)**. On the validation set the model achieved **accuracy 0.8697**.

### C. Multilayer Perceptron (MLP)

The Multilayer Perceptron is a type of artificial neural network with one or more hidden layers of neurons with nonlinear activation functions. This architecture can model complex nonlinear relationships between input features and target classes.

Hyperparameter grid:

- `hidden_layer_sizes`: hidden layer dimensions. Values: [(128,), (256, 128)].
- `alpha`: L2 regularization parameter. Values: [0.0001, 0.05].
- `max_iter`: maximum number of iterations, set to 60 with early stopping enabled.

Best hyperparameters: **hidden_layer_sizes = (256, 128), alpha = 0.05, max_features = 5000, ngram_range = (1, 1)**. Validation accuracy was **0.9746**.

*Table 1 – Performance in the original space*

| Model | Accuracy |
|---|---|
| Logistic Regression | 0.8870 |
| SVM | 0.8697 |
| MLP | 0.9746 |

Table 1 compares the models and shows clearly that the MLP gave the best results.

## V. Dimensionality Reduction

Latent Semantic Analysis (LSA) was applied to the TF-IDF matrix to address the challenges of working with high-dimensional, sparse data. Singular Value Decomposition (SVD) compressed the data into a smaller set of dense latent topics, making it much easier to process. SVD is a generalization of Principal Component Analysis (PCA) that can be applied directly to the data matrix without forming a covariance matrix, which would destroy the sparse structure of the TF-IDF matrix and greatly increase memory requirements.

Unlike plain TF-IDF, LSA uncovers hidden semantic relationships between words, allowing similar terms to be recognized even when they do not appear together in the same documents.

`n_components` was searched over [100, 300], with the optimal value chosen by hyperparameter search.

In the reduced space, after cross-validation and tuning, the new best hyperparameters were:

- Logistic Regression: C = 10, penalty = 'l2', solver = 'lbfgs', n_components = 300, ngram_range = (1, 2)
- SVM: C = 10, n_components = 300, ngram_range = (1, 2)
- MLP: hidden_layer_sizes = (256, 128), alpha = 0.05, n_components = 300, ngram_range = (1, 1)

*Table 2 – Performance in the reduced space*

| Model | Accuracy |
|---|---|
| Logistic Regression | 0.6691 |
| SVM | 0.6763 |
| MLP | 0.9384 |

After dimensionality reduction, only the MLP kept high performance. Logistic regression and SVM degraded significantly compared with the original space. Dimensionality reduction hurt the linear models most, which can be explained by the sparse TF-IDF matrix already separating the classes well, so LSA compression loses discriminative information. Thanks to its nonlinear activation functions, the MLP makes better use of the compact LSA representation.

## VI. BERT Embeddings with an MLP Classifier

Unlike the models above, which use TF-IDF vectorization, this approach is based on contextual embeddings from a pretrained BERT model, a fundamentally different paradigm of text representation.

BERT (Bidirectional Encoder Representations from Transformers) generates contextual word embeddings by taking the whole sentence context into account in both directions. The `bert-base-uncased` model was used, encoding each tweet into a 768-dimensional vector.

The embeddings were normalized with *StandardScaler*. An MLP was chosen as the classifier, since it gave the best results in the earlier experiments and its ability to model nonlinear relationships makes it the best fit for the generated embeddings.

Hyperparameter grid:

- `hidden_layer_sizes`: hidden layer dimensions. Values: [(256,), (512,), (256, 128), (512, 256)].
- `alpha`: L2 regularization parameter. Values: [0.0001, 0.001, 0.01].
- `learning_rate`: learning rate update strategy. Values: (constant, adaptive).
- `activation`: activation function. Values: (relu, tanh, logistic).
- `max_iter`: maximum number of iterations, set to 100 with early stopping enabled.

Best hyperparameters: **hidden_layer_sizes = (256, 128), alpha = 0.01, activation = relu, learning_rate = adaptive**. On the validation set the model achieved **accuracy 0.9452**.

## VII. Conclusion

The best model is the MLP combined with the TF-IDF representation, reaching the highest accuracy of 97.46%. Applying LSA dimensionality reduction did not improve performance for any of the algorithms.

The confusion matrix of the best model confirms that all three sentiment classes are classified with high precision and that errors are evenly distributed across classes, with no pronounced tendency to systematically confuse particular pairs of classes.

The BERT-embedding model also reached a high accuracy of 94.52%, a solid result. The slightly lower score compared with the best model can be explained by the fact that embeddings without fine-tuning the whole model do not fully exploit the semantic potential of contextual representations, which leaves room for further improvement.

![Confusion matrix of the best model](images/confusion_matrix.png)

*Figure 2 – Confusion matrix of the best model (MLP, TF-IDF)*
