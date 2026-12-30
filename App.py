# Student ID: 13890203
# Name: 王勇興

from pathlib import Path  # Used to find the CSV file next to this script

import pandas as pd  # Used to load and handle the table of wines
import plotly.express as px  # Used to draw the interactive figures
import streamlit as st  # Used to build the web app
from sklearn.ensemble import ExtraTreesClassifier  # Model 4: many highly randomised trees
from sklearn.ensemble import HistGradientBoostingClassifier  # Model 5: trees that correct each other
from sklearn.ensemble import RandomForestClassifier  # Model 3: many trees that vote together
from sklearn.linear_model import LogisticRegression  # Model 1: simple linear baseline
from sklearn.metrics import accuracy_score  # Share of predictions that are correct
from sklearn.metrics import classification_report  # Precision, recall and F1 for each class
from sklearn.metrics import confusion_matrix  # Table of actual class against predicted class
from sklearn.metrics import f1_score  # Balance between precision and recall
from sklearn.metrics import precision_score  # How often a predicted class is right
from sklearn.metrics import recall_score  # How much of each real class is found
from sklearn.model_selection import train_test_split  # Splits data into training and test sets
from sklearn.neighbors import KNeighborsClassifier  # Model 2: looks at the most similar wines
from sklearn.pipeline import make_pipeline  # Joins scaling and the model into one object
from sklearn.preprocessing import StandardScaler  # Puts all attributes on the same scale

DATA_FILE = Path(__file__).parent / "winequality-white.csv"  # Location of the dataset
TARGET = "quality"  # Name of the output column
SEED = 42  # Fixed random seed so that results can be repeated
BLUE = "#2a78d6"  # One main colour used in all figures
GRADES = ["Standard (3-5)", "Good (6)", "Premium (7-9)"]  # Names of the three quality grades
FEATURES = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar"]  # Attributes 1 to 4
FEATURES += ["chlorides", "free sulfur dioxide", "total sulfur dioxide", "density"]  # Attributes 5 to 8
FEATURES += ["pH", "sulphates", "alcohol"]  # Attributes 9 to 11
MODEL_NAMES = ["Logistic Regression", "K-Nearest Neighbors", "Random Forest"]  # First three models
MODEL_NAMES += ["Extra Trees", "Gradient Boosting"]  # Last two models


@st.cache_data  # Remember the result so the file is read only once
def load_data(source):  # Read the dataset from a path or an uploaded file
    data = pd.read_csv(source, sep=None, engine="python")  # Detect the separator (; or ,) automatically
    data.columns = [str(name).strip() for name in data.columns]  # Remove stray spaces from column names
    return data  # Give the table back to the caller


def make_target(quality, use_grades):  # Build the class label that the models will predict
    if not use_grades:  # The user wants the original quality scores
        return quality.astype(int).astype(str)  # Return each score as a text label
    return pd.cut(quality, bins=[-1, 5, 6, 10], labels=GRADES).astype(str)  # Group scores into three grades


def build_model(name, trees, neighbors):  # Create one untrained model from its name
    if name == "Logistic Regression":  # Linear baseline
        model = LogisticRegression(max_iter=2000)  # Allow enough steps to converge
    elif name == "K-Nearest Neighbors":  # Similarity-based model
        model = KNeighborsClassifier(n_neighbors=neighbors, weights="distance")  # Closer wines count more
    elif name == "Random Forest":  # Voting trees
        model = RandomForestClassifier(n_estimators=trees, random_state=SEED, n_jobs=-1)  # Use all CPU cores
    elif name == "Extra Trees":  # More randomised voting trees
        model = ExtraTreesClassifier(n_estimators=trees, random_state=SEED, n_jobs=-1)  # Use all CPU cores
    else:  # The only remaining choice is Gradient Boosting
        model = HistGradientBoostingClassifier(random_state=SEED)  # Fast boosting with default settings
    return make_pipeline(StandardScaler(), model)  # Scale the inputs first, then apply the model


@st.cache_resource(max_entries=30, show_spinner=False)  # Keep recent trained models so they are not retrained
def train_model(name, x_train, y_train, trees, neighbors):  # Train one model
    return build_model(name, trees, neighbors).fit(x_train, y_train)  # Learn from the training data only


def score_model(y_true, y_pred):  # Calculate the evaluation metrics for one model
    options = {"average": "weighted", "zero_division": 0}  # Weight each class by its number of wines
    scores = {"Accuracy": accuracy_score(y_true, y_pred)}  # Overall share of correct predictions
    scores["Precision"] = precision_score(y_true, y_pred, **options)  # Weighted precision
    scores["Recall"] = recall_score(y_true, y_pred, **options)  # Weighted recall
    scores["F1 score"] = f1_score(y_true, y_pred, **options)  # Weighted F1 score
    scores["Macro F1"] = f1_score(y_true, y_pred, average="macro", zero_division=0)  # Every class counts equally
    return scores  # Give all metrics back as a dictionary


st.set_page_config(page_title="White Wine Classifier", page_icon="🍷", layout="wide")  # Set up the page
st.title("White Wine Quality Classifier")  # Main heading
st.write("Compare five machine learning models, then predict the quality of your own wine.")  # Short introduction

st.sidebar.header("Settings")  # Heading of the settings panel
upload = st.sidebar.file_uploader("Use another CSV file (optional)", type="csv")  # Let the user replace the data
if upload is None and not DATA_FILE.exists():  # There is no dataset to work with
    st.info("Please upload winequality-white.csv in the sidebar to start.")  # Tell the user what to do
    st.stop()  # Do not run the rest of the app
raw = load_data(upload if upload is not None else str(DATA_FILE))  # Load the uploaded file or the default file
missing = [name for name in FEATURES + [TARGET] if name not in raw.columns]  # Look for missing columns
if missing:  # At least one required column is absent
    st.error("The file is missing these columns: " + ", ".join(missing))  # Explain the problem
    st.stop()  # Do not run the rest of the app
raw = raw[FEATURES + [TARGET]].dropna()  # Keep the needed columns and drop incomplete rows

target_choice = st.sidebar.radio("What to predict", ["Three quality grades", "Original quality scores"])  # Target
use_grades = target_choice == "Three quality grades"  # True when the three grades are chosen
drop_copies = st.sidebar.checkbox("Remove duplicate wines")  # Option for a stricter test
test_percent = st.sidebar.slider("Test set size (%)", 10, 40, 20, step=5)  # Share of data kept for testing
chosen = st.sidebar.multiselect("Models to train", MODEL_NAMES, default=MODEL_NAMES)  # Models to compare
trees = st.sidebar.slider("Trees (Random Forest, Extra Trees)", 50, 500, 300, step=50)  # Number of trees
neighbors = st.sidebar.slider("Neighbors (K-Nearest Neighbors)", 1, 31, 15, step=2)  # Number of neighbors
if not chosen:  # The user removed every model
    st.warning("Please choose at least one model in the sidebar.")  # Ask for a choice
    st.stop()  # Do not run the rest of the app

copies = int(raw.duplicated().sum())  # Count the rows that repeat an earlier row
wines = raw.drop_duplicates() if drop_copies else raw  # Apply the duplicate option
wines = wines.reset_index(drop=True)  # Number the rows again from zero
labels = make_target(wines[TARGET], use_grades)  # Create the class labels
counts = labels.value_counts()  # Count the wines in each class
if len(counts) < 2 or counts.min() < 2:  # A fair split needs two classes with two wines each
    st.error("Each class needs at least two wines, and there must be at least two classes.")  # Explain the problem
    st.stop()  # Do not run the rest of the app
class_order = [name for name in GRADES if name in counts.index]  # Order of the three grades
if not use_grades:  # The original scores are used instead
    class_order = sorted(counts.index, key=int)  # Order the scores from low to high

split = train_test_split(wines[FEATURES], labels, test_size=test_percent / 100, random_state=SEED, stratify=labels)  # Split
x_train, x_test, y_train, y_test = split  # Name the four parts of the split
models = {}  # Will hold the trained models
predictions = {}  # Will hold the test predictions of each model
rows = []  # Will hold the metrics of each model
with st.spinner("Training the models..."):  # Show a message while training
    for name in chosen:  # Go through the chosen models one by one
        models[name] = train_model(name, x_train, y_train, trees, neighbors)  # Train the model
        predictions[name] = models[name].predict(x_test)  # Predict the held-out test wines
        rows.append({"Model": name, **score_model(y_test, predictions[name])})  # Save the metrics
results = pd.DataFrame(rows).set_index("Model").sort_values("F1 score", ascending=False)  # Best model first
best = results.index[0]  # Name of the model with the highest F1 score

data_tab, chart_tab, result_tab, predict_tab = st.tabs(["Dataset", "Charts", "Model results", "Predict a wine"])  # Tabs

with data_tab:  # Contents of the first tab
    boxes = st.columns(4)  # Four boxes side by side
    boxes[0].metric("Wines used", f"{len(wines):,}")  # Number of rows in use
    boxes[1].metric("Attributes", len(FEATURES))  # Number of input columns
    boxes[2].metric("Classes", len(class_order))  # Number of classes to predict
    boxes[3].metric("Duplicate rows in file", f"{copies:,}")  # Number of repeated rows
    st.subheader("Wine data")  # Heading for the table
    st.dataframe(wines)  # Show the full table
    st.subheader("Summary statistics")  # Heading for the summary
    st.dataframe(wines.describe().T.round(3))  # Show mean, spread and range of each column

with chart_tab:  # Contents of the second tab
    st.subheader("Number of wines in each class")  # Heading for the first figure
    class_table = counts.reindex(class_order).rename_axis("Class").reset_index(name="Wines")  # Prepare the counts
    figure = px.bar(class_table, x="Class", y="Wines", text="Wines", color_discrete_sequence=[BLUE])  # Bar chart
    figure.update_xaxes(type="category")  # Treat scores as names, not as numbers
    st.plotly_chart(figure, key="classes")  # Show the figure
    feature = st.selectbox("Attribute to compare", FEATURES, index=FEATURES.index("alcohol"))  # Choose an attribute
    st.subheader(f"{feature} by class")  # Heading for the second figure
    box_data = wines.assign(Class=labels)  # Add the class label to the table
    order = {"Class": class_order}  # Keep the classes in a sensible order
    figure = px.box(box_data, x="Class", y=feature, category_orders=order, color_discrete_sequence=[BLUE])  # Box plot
    figure.update_xaxes(type="category")  # Treat scores as names, not as numbers
    st.plotly_chart(figure, key="boxes")  # Show the figure
    st.subheader("Correlation between attributes")  # Heading for the third figure
    matrix = wines.corr().round(2)  # Correlation of every pair of columns
    figure = px.imshow(matrix, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)  # Heatmap
    figure.update_layout(height=650)  # Make the heatmap tall enough to read
    st.plotly_chart(figure, key="correlation")  # Show the figure

with result_tab:  # Contents of the third tab
    baseline = y_test.value_counts(normalize=True).max()  # Accuracy of always guessing the largest class
    boxes = st.columns([2, 1, 1, 1])  # Four boxes, the first one wider
    boxes[0].metric("Best model", best)  # Model with the highest F1 score
    boxes[1].metric("Accuracy", f"{results.loc[best, 'Accuracy']:.1%}")  # Its accuracy
    boxes[2].metric("F1 score", f"{results.loc[best, 'F1 score']:.1%}")  # Its weighted F1 score
    boxes[3].metric("Baseline accuracy", f"{baseline:.1%}")  # The score that a useful model must beat
    st.caption(f"Tested on {len(y_test):,} held-out wines. Baseline: always guess the largest class.")  # Explain test
    if copies and not drop_copies:  # The repeated rows are still in the data
        note = f"The file has {copies:,} duplicate rows, so some test wines also appear in the training set. "  # Part 1
        st.warning(note + "Tick 'Remove duplicate wines' in the sidebar for a stricter score.")  # Show the warning
    st.subheader("Model comparison")  # Heading for the metrics table
    st.dataframe(results.style.format("{:.3f}"))  # Show all metrics with three decimals
    chart_data = results.reset_index()  # Turn the model names back into a column
    figure = px.bar(chart_data, x="F1 score", y="Model", orientation="h", text_auto=".3f")  # Compare the F1 scores
    figure.update_traces(marker_color=BLUE)  # Use the main colour
    figure.update_yaxes(autorange="reversed", title=None)  # Put the best model at the top
    figure.update_xaxes(range=[0, 1])  # Start at zero so that the bars are fair
    st.plotly_chart(figure, key="comparison")  # Show the figure
    detail = st.selectbox("Model to inspect", list(results.index))  # Choose one model for details
    left, right = st.columns(2)  # Two columns side by side
    left.subheader("Confusion matrix")  # Heading for the left figure
    matrix = confusion_matrix(y_test, predictions[detail], labels=class_order)  # Count the right and wrong answers
    names = {"x": "Predicted", "y": "Actual", "color": "Wines"}  # Axis names
    figure = px.imshow(matrix, x=class_order, y=class_order, text_auto=True, labels=names)  # Draw the matrix
    figure.update_layout(coloraxis={"colorscale": "Blues", "showscale": False})  # Darker blue means more wines
    figure.update_xaxes(type="category")  # Treat scores as names on the horizontal axis
    figure.update_yaxes(type="category")  # Treat scores as names on the vertical axis
    left.plotly_chart(figure, key="confusion")  # Show the matrix
    right.subheader("Results for each class")  # Heading for the right table
    report = classification_report(y_test, predictions[detail], output_dict=True, zero_division=0)  # Class metrics
    report = pd.DataFrame(report).T.loc[class_order].rename(columns={"support": "wines"})  # Keep the class rows
    report = report.astype({"wines": int})  # Show the number of wines without decimals
    right.dataframe(report.round(3))  # Show the table
    last_step = models[detail][-1]  # The classifier inside the pipeline
    if hasattr(last_step, "feature_importances_"):  # Only the two forest models provide this
        st.subheader("Most important attributes")  # Heading for the importance figure
        importance = pd.DataFrame({"Attribute": FEATURES, "Importance": last_step.feature_importances_})  # Table
        importance = importance.sort_values("Importance")  # Put the most important attribute at the top
        figure = px.bar(importance, x="Importance", y="Attribute", orientation="h", text_auto=".3f")  # Bar chart
        figure.update_traces(marker_color=BLUE)  # Use the main colour
        figure.update_yaxes(title=None)  # The names explain themselves
        st.plotly_chart(figure, key="importance")  # Show the figure

with predict_tab:  # Contents of the fourth tab
    st.subheader("Enter the wine's measurements")  # Heading for the inputs
    picked = st.selectbox("Model to use", list(results.index))  # The best model is listed first
    values = {}  # Will hold the numbers that the user enters
    columns = st.columns(3)  # Three columns of sliders
    for number, name in enumerate(FEATURES):  # Create one slider for each attribute
        low, high = float(wines[name].min()), float(wines[name].max())  # Range seen in the data
        middle = float(wines[name].median())  # Typical value used as the starting point
        digits = 5 if name == "density" else 3 if name == "chlorides" else 2  # Decimals needed by the attribute
        step = 10.0 ** -digits  # Smallest change of the slider
        slot = columns[number % 3]  # Spread the sliders over the columns
        values[name] = slot.slider(name, low, high, middle, step=step, format=f"%.{digits}f")  # Draw the slider
    wine = pd.DataFrame([values])[FEATURES]  # Turn the inputs into a one-row table
    answer = models[picked].predict(wine)[0]  # Predict the class of this wine
    st.success(f"Predicted quality: {answer}")  # Show the classification result
    chances = models[picked].predict_proba(wine)[0]  # Estimated probability of each class
    table = pd.DataFrame({"Class": models[picked].classes_, "Probability": chances})  # Put them in a table
    table = table.set_index("Class").loc[class_order].reset_index()  # Sort the classes from low to high
    figure = px.bar(table, x="Class", y="Probability", text_auto=".1%", color_discrete_sequence=[BLUE])  # Bar chart
    figure.update_xaxes(type="category")  # Treat scores as names, not as numbers
    figure.update_yaxes(range=[0, 1], tickformat=".0%")  # Show the scale from 0% to 100%
    st.plotly_chart(figure, key="probability")  # Show the figure