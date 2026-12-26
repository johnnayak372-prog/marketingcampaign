# Marketing Campaign Analysis & Customer Segmentation

A Streamlit deployment of the workflow in `MARKETING_CAMPAIGN.ipynb`.

## Features
- Upload an Excel marketing-campaign dataset (`.xlsx` or `.xls`).
- Remove duplicate rows and apply the notebook's cleaning and feature-engineering steps.
- Scale numeric variables and one-hot encode categorical variables.
- Evaluate K-Means values from K=2 through K=9 (limited by available rows) using inertia and silhouette score.
- Assign customer segments and calculate Silhouette, Davies-Bouldin, and Calinski-Harabasz metrics.
- Visualize segments using PCA.
- Compare K-Means with Agglomerative clustering.
- Download customer segments, cluster profiles, K-selection scores, and model comparison CSV files.

## Project structure
```text
marketing_campaign_deployment/
├── app.py
├── requirements.txt
├── README.md
├── Dockerfile
├── .gitignore
└── .streamlit/
    └── config.toml
```

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Start the app:
   ```bash
   streamlit run app.py
   ```
6. Open the local URL printed by Streamlit (normally http://localhost:8501).
7. Upload your marketing campaign Excel file.

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and the other project files.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Select **Create app**, choose your repository and branch, and set the main file path to `app.py`.
4. Deploy. Streamlit installs packages from `requirements.txt`.
5. Open the deployed URL and upload the Excel dataset.

## Deploy with Docker
Build:
```bash
docker build -t marketing-campaign-segmentation .
```
Run:
```bash
docker run --rm -p 8501:8501 marketing-campaign-segmentation
```
Open http://localhost:8501.

## Dataset notes
The notebook's feature engineering assumes the marketing campaign dataset may contain columns such as `Income`, `Year_Birth`, `Dt_Customer`, `Mnt*`, `NumWebPurchases`, `NumCatalogPurchases`, `NumStorePurchases`, `Kidhome`, `Teenhome`, and campaign response columns. The app uses columns that are present and reports an error if the remaining data cannot be clustered.

The age calculation deliberately uses 2014 as the dataset reference year, matching the notebook. It does not use the current year.

## Output files
- `customer_segments.csv`
- `cluster_profiles.csv`
- `k_selection_scores.csv`
- `model_comparison.csv`

## Important
This is an unsupervised customer-segmentation project. Cluster numbers are group labels, not customer quality rankings or predictions of campaign acceptance.
