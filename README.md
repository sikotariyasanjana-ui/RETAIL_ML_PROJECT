# Retail ML Recommendation System

A Machine Learning-powered retail recommendation system built with Streamlit.

## Features

- Product recommendations using similarity matrix
- Customer segmentation using K-Means clustering
- Interactive Streamlit web interface
- Pre-trained ML models with Joblib

---

## Project Structure

```text
Retail_ML_Project/
│
├── assets/
│   └── logo.png
│
├── models/
│   ├── kmeans_model.joblib
│   ├── product_names.joblib
│   ├── scaler.joblib
│   └── similarity_matrix.joblib
│
├── app.py
├── view_models.py
├── online_retail.csv
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Requirements

- Python 3.9+
- Git
- Streamlit

---

## Installation

### Clone Repository

```bash
git clone https://github.com/sikotariyasanjana-ui/Retail_ML_Project
cd Retail_ML_Project
```

### Create Virtual Environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Linux/Mac:

```bash
python3 -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Streamlit App

```bash
streamlit run app.py
```

After running the command, open:

```text
http://localhost:8501
```

in your browser.

---

## Generate requirements.txt

If requirements.txt is missing:

```bash
pip freeze > requirements.txt
```

Example:

```text
streamlit
pandas
numpy
scikit-learn
joblib
matplotlib
seaborn
```

---

## Example Streamlit App

```python
import streamlit as st
import joblib

st.title("Retail Product Recommendation System")

similarity = joblib.load("models/similarity_matrix.joblib")
products = joblib.load("models/product_names.joblib")

selected_product = st.selectbox(
    "Select a Product",
    products
)

if st.button("Recommend"):
    idx = products.index(selected_product)

    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    st.subheader("Recommended Products")

    for i in scores[1:6]:
        st.write(products[i[0]])
```

---

## Running Model Check

```bash
python view_models.py
```

Expected Output:

```text
Loading: models/similarity_matrix.joblib
Type: <class 'numpy.ndarray'>
Matrix shape: (3885, 3885)
```

---

## Git Commands

Initial Push:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/sikotariyasanjana-ui/Retail_ML_Project
git push -u origin main
```

Update Project:

```bash
git add .
git commit -m "Project update"
git push
```

---

## Troubleshooting

### Streamlit Not Found

```bash
pip install streamlit
```

### Module Not Found

```bash
pip install -r requirements.txt
```

### Port Already In Use

```bash
streamlit run app.py --server.port 8502
```

---

## License

Educational and learning purposes.