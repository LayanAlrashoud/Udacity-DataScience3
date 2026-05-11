# Customer Review Recommendation Prediction

This project builds a machine learning pipeline to predict whether a customer recommends a clothing item based on their review and product information.

The dataset contains numerical, categorical, and text features. The target column is `Recommended IND`, where `1` means the customer recommends the product and `0` means the customer does not recommend the product.

## Getting Started

These instructions explain how to run the project on your local machine.

### Dependencies

The project requires the following Python libraries:

```bash
pandas
numpy
matplotlib
seaborn
scikit-learn
spacy
```

You also need to download the English language model for spaCy:

```bash
python -m spacy download en_core_web_sm
```

### Installation

1. Clone the repository:

```bash
git clone <your-repository-link>
```

2. Navigate to the project folder:

```bash
cd <project-folder-name>
```

3. Install the required packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn spacy
```

4. Download the spaCy English language model:

```bash
python -m spacy download en_core_web_sm
```

5. Make sure the dataset is saved in the following path:

```bash
data/reviews.csv
```

6. Run the notebook or Python file that contains the pipeline code.

## The Data

The dataset has been anonymized and cleaned of missing values.

The dataset includes the following features:

- `Clothing ID`: An integer categorical variable that refers to the clothing item being reviewed.
- `Age`: The age of the reviewer.
- `Title`: The title of the customer review.
- `Review Text`: The full text of the customer review.
- `Positive Feedback Count`: The number of customers who found the review helpful.
- `Division Name`: The high-level division of the product.
- `Department Name`: The department name of the product.
- `Class Name`: The class name of the product.

The target column is:

- `Recommended IND`: A binary target variable where `1` means the customer recommends the product and `0` means the customer does not recommend the product.

## Project Pipeline

### 1. Load Data

The data is loaded using pandas from the `data/reviews.csv` file.

```python
df = pd.read_csv('data/reviews.csv')
```

The dataset is inspected using:

```python
df.info()
df.head()
```

### 2. Prepare Features and Target

The target column is separated from the feature columns.

```python
X = data.drop('Recommended IND', axis=1)
y = data['Recommended IND'].copy()
```

The data is then split into training and testing sets.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.1,
    shuffle=True,
    random_state=27
)
```

### 3. Data Exploration

Exploratory Data Analysis was performed to better understand the dataset before training the model.

The exploration included:

- Checking general information about the training data.
- Visualizing the target distribution.
- Exploring the relationship between age and recommendation status.
- Checking for missing values.

The visualizations used in this step include:

- A count plot for `Recommended IND`
- A box plot for age distribution by recommendation status

### 4. Build the Machine Learning Pipeline

A machine learning pipeline was built using Scikit-learn to handle numerical, categorical, and text data.

The pipeline includes preprocessing steps for each type of feature.

#### Numerical Features

The numerical features are standardized using `StandardScaler`.

The numerical columns are:

- `Age`
- `Positive Feedback Count`

#### Categorical Features

The categorical features are encoded using `OneHotEncoder`.

The categorical columns are:

- `Division Name`
- `Department Name`
- `Class Name`

#### Text Feature

The `Review Text` column is processed using spaCy and TF-IDF.

A custom spaCy tokenizer is used to:

- Convert text to lowercase.
- Lemmatize words.
- Remove stop words.
- Keep alphabetic tokens only.

Then, `TfidfVectorizer` converts the cleaned text into numerical features.

### 5. Train the Model

The classifier used in this project is `RandomForestClassifier`.

The full pipeline combines preprocessing and model training in one workflow.

```python
main_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=27))
])
```

The model is trained on the training set and evaluated on the test set.

### 6. Fine-Tune the Pipeline

Hyperparameter tuning is performed using `GridSearchCV`.

The parameters tested are:

```python
param_grid = {
    'classifier__n_estimators': [100, 200],
    'classifier__max_depth': [10, 20, None],
    'preprocessor__text__ngram_range': [(1, 1), (1, 2)]
}
```

The best model is selected based on accuracy.

## Testing

The final model is evaluated using the test set.

The evaluation is done using `classification_report`, which shows:

- Precision
- Recall
- F1-score
- Accuracy

```python
classification_report(y_test, y_pred_final)
```

## Break Down Tests

The testing step compares the model predictions with the actual values from the test set.

The classification report shows how well the model performs for both classes:

- `0`: Not Recommended
- `1`: Recommended

This helps evaluate whether the model can correctly classify customer reviews as recommended or not recommended.

## Project Instructions

This project includes the following steps:

- Load and inspect the dataset.
- Separate the features and target column.
- Split the data into training and testing sets.
- Perform exploratory data analysis.
- Build a preprocessing pipeline for numerical, categorical, and text data.
- Use spaCy for NLP preprocessing.
- Use TF-IDF to convert review text into numerical features.
- Train a Random Forest classification model.
- Fine-tune the model using GridSearchCV.
- Evaluate the final model using classification metrics.

## Built With

- [Python](https://www.python.org/) - Main programming language
- [Pandas](https://pandas.pydata.org/) - Data loading and manipulation
- [Matplotlib](https://matplotlib.org/) - Data visualization
- [Seaborn](https://seaborn.pydata.org/) - Statistical data visualization
- [Scikit-learn](https://scikit-learn.org/) - Machine learning pipeline, preprocessing, training, tuning, and evaluation
- [spaCy](https://spacy.io/) - Natural language processing and lemmatization

## License

This project is for educational purposes.

## License

[License](LICENSE.txt)
