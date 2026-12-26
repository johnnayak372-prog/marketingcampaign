import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score
)
from sklearn.decomposition import PCA

RANDOM_STATE = 42

st.set_page_config(page_title="Marketing Campaign Customer Segmentation",
                   page_icon="📊", layout="wide")
sns.set_theme(style="whitegrid")

st.title("📊 Marketing Campaign Analysis & Customer Segmentation")
st.write(
    "Upload the marketing campaign Excel dataset to clean customer data, "
    "discover customer groups with K-Means, compare clustering methods, "
    "and download the results."
)

def prepare_data(df):
    data = df.copy().drop_duplicates()

    if "Dt_Customer" in data.columns:
        data["Dt_Customer"] = pd.to_datetime(data["Dt_Customer"], errors="coerce")

    if "Income" in data.columns:
        data["Income"] = pd.to_numeric(data["Income"], errors="coerce")
        if data["Income"].notna().any():
            data["Income"] = data["Income"].fillna(data["Income"].median())

    if "Year_Birth" in data.columns:
        data["Age"] = 2014 - pd.to_numeric(data["Year_Birth"], errors="coerce")

    if "Dt_Customer" in data.columns:
        reference_date = data["Dt_Customer"].max()
        if pd.notna(reference_date):
            data["Customer_Tenure_Days"] = (
                reference_date - data["Dt_Customer"]
            ).dt.days

    spend_cols = [c for c in data.columns if c.startswith("Mnt")]
    purchase_cols = [c for c in [
        "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"
    ] if c in data.columns]
    campaign_cols = [c for c in [
        "AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3",
        "AcceptedCmp4", "AcceptedCmp5", "Response"
    ] if c in data.columns]

    if spend_cols:
        data["Total_Spending"] = data[spend_cols].sum(axis=1)
    if purchase_cols:
        data["Total_Purchases"] = data[purchase_cols].sum(axis=1)
    if {"Kidhome", "Teenhome"}.issubset(data.columns):
        data["Children_Teenagers"] = data["Kidhome"] + data["Teenhome"]
    if campaign_cols:
        data["Campaign_Acceptances"] = data[campaign_cols].sum(axis=1)

    if "Age" in data.columns:
        data = data[data["Age"].between(18, 100)]

    if "Income" in data.columns and len(data):
        income_cap = data["Income"].quantile(0.995)
        data = data[data["Income"] <= income_cap]

    drop_cols = [c for c in [
        "ID", "Year_Birth", "Dt_Customer", "Z_CostContact", "Z_Revenue"
    ] if c in data.columns]
    data = data.drop(columns=drop_cols)

    return data, spend_cols

def build_features(data):
    feature_data = data.copy()
    numeric_features = feature_data.select_dtypes(include=np.number).columns.tolist()
    categorical_features = feature_data.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    constant_cols = [
        c for c in feature_data.columns
        if feature_data[c].nunique(dropna=False) <= 1
    ]
    feature_data = feature_data.drop(columns=constant_cols)
    numeric_features = [c for c in numeric_features if c in feature_data.columns]
    categorical_features = [c for c in categorical_features if c in feature_data.columns]

    if not numeric_features and not categorical_features:
        raise ValueError("No usable numeric or categorical features were found.")

    transformers = []
    if numeric_features:
        numeric_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("num", numeric_transformer, numeric_features))

    if categorical_features:
        try:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
        categorical_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", encoder)
        ])
        transformers.append(("cat", categorical_transformer, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers)
    X = preprocessor.fit_transform(feature_data)
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Preprocessing produced missing or infinite feature values.")
    return X, numeric_features, categorical_features

uploaded = st.file_uploader(
    "Upload marketing_campaign.xlsx",
    type=["xlsx", "xls"],
    help="Upload the Excel dataset used in the notebook."
)

if uploaded is not None:
    try:
        raw = pd.read_excel(uploaded)
        st.subheader("1. Dataset overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Original rows", f"{raw.shape[0]:,}")
        c2.metric("Columns", f"{raw.shape[1]:,}")
        c3.metric("Duplicate rows", f"{int(raw.duplicated().sum()):,}")
        st.dataframe(raw.head(10), use_container_width=True)

        data, spend_cols = prepare_data(raw)
        if len(data) < 3:
            st.error("Not enough valid customer rows remain after cleaning.")
            st.stop()

        st.subheader("2. Cleaned data")
        st.write(f"Rows after cleaning: **{len(data):,}** | Columns: **{data.shape[1]}**")
        st.dataframe(data.head(10), use_container_width=True)

        X, numeric_features, categorical_features = build_features(data)
        st.caption(
            f"Features used: {len(numeric_features)} numeric and "
            f"{len(categorical_features)} categorical. "
            f"Processed matrix: {X.shape[0]} × {X.shape[1]}."
        )

        max_k = min(9, len(data) - 1)
        if max_k < 2:
            st.error("At least three valid customers are required for clustering.")
            st.stop()

        st.subheader("3. Select the number of customer segments")
        k_values = list(range(2, max_k + 1))
        with st.spinner("Evaluating candidate cluster counts..."):
            score_rows = []
            for k in k_values:
                model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
                labels = model.fit_predict(X)
                score_rows.append({
                    "k": k,
                    "inertia": model.inertia_,
                    "silhouette": silhouette_score(X, labels)
                })
        scores = pd.DataFrame(score_rows)
        suggested_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
        selected_k = st.slider(
            "Number of clusters (K)", min_value=2, max_value=max_k,
            value=suggested_k
        )
        st.info(f"Best K by silhouette score: **{suggested_k}**")
        st.dataframe(scores.round(4), use_container_width=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(scores["k"], scores["inertia"], marker="o")
        axes[0].set_title("Elbow Method")
        axes[0].set_xlabel("Number of clusters (K)")
        axes[0].set_ylabel("Inertia")
        axes[1].plot(scores["k"], scores["silhouette"], marker="o")
        axes[1].set_title("Silhouette Score")
        axes[1].set_xlabel("Number of clusters (K)")
        axes[1].set_ylabel("Silhouette")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("4. K-Means customer segmentation")
        kmeans = KMeans(n_clusters=selected_k, random_state=RANDOM_STATE, n_init=20)
        labels = kmeans.fit_predict(X)
        segmented = data.copy()
        segmented["Cluster"] = labels

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Silhouette Score", f"{silhouette_score(X, labels):.4f}")
        metric2.metric("Davies-Bouldin Index", f"{davies_bouldin_score(X, labels):.4f}")
        metric3.metric("Calinski-Harabasz Score", f"{calinski_harabasz_score(X, labels):.2f}")

        cluster_size = segmented["Cluster"].value_counts().sort_index()
        cluster_profile = pd.DataFrame({
            "Customer_Count": cluster_size,
            "Customer_Percent": (cluster_size / len(segmented) * 100).round(2)
        })
        numeric_cols = segmented.select_dtypes(include=np.number).columns.tolist()
        numeric_cols = [c for c in numeric_cols if c != "Cluster"]
        means = segmented.groupby("Cluster")[numeric_cols].mean().round(2)
        cluster_profile = cluster_profile.join(means)

        st.markdown("**Customer segment profiles**")
        st.dataframe(cluster_profile, use_container_width=True)
        st.markdown("**Segment sizes**")
        fig, ax = plt.subplots(figsize=(8, 4))
        cluster_size.plot(kind="bar", ax=ax)
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Number of customers")
        ax.set_title("Customers in each segment")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("5. PCA visualization")
        if X.shape[1] >= 2:
            pca = PCA(n_components=2, random_state=RANDOM_STATE)
            coords = pca.fit_transform(X)
            plot_df = pd.DataFrame({
                "PC1": coords[:, 0], "PC2": coords[:, 1],
                "Cluster": labels.astype(str)
            })
            fig, ax = plt.subplots(figsize=(9, 6))
            sns.scatterplot(
                data=plot_df, x="PC1", y="PC2", hue="Cluster",
                palette="tab10", alpha=0.7, s=35, ax=ax
            )
            ax.set_title("Customer Segments – PCA Projection")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                "Variance explained by the first two components: "
                f"{pca.explained_variance_ratio_.sum() * 100:.2f}%"
            )
        else:
            st.warning("PCA visualization requires at least two processed features.")

        st.subheader("6. Agglomerative clustering comparison")
        with st.spinner("Running hierarchical clustering comparison..."):
            hierarchical = AgglomerativeClustering(
                n_clusters=selected_k, linkage="ward"
            )
            hier_labels = hierarchical.fit_predict(X)
        comparison = pd.DataFrame({
            "Model": ["K-Means", "Agglomerative"],
            "Silhouette": [
                silhouette_score(X, labels),
                silhouette_score(X, hier_labels)
            ],
            "Davies_Bouldin": [
                davies_bouldin_score(X, labels),
                davies_bouldin_score(X, hier_labels)
            ]
        })
        st.dataframe(comparison.round(4), use_container_width=True)

        st.subheader("7. Download project results")
        outputs = {
            "customer_segments.csv": segmented.to_csv(index=False).encode("utf-8"),
            "cluster_profiles.csv": cluster_profile.to_csv().encode("utf-8"),
            "k_selection_scores.csv": scores.to_csv(index=False).encode("utf-8"),
            "model_comparison.csv": comparison.to_csv(index=False).encode("utf-8")
        }
        cols = st.columns(2)
        for idx, (filename, content) in enumerate(outputs.items()):
            with cols[idx % 2]:
                st.download_button(
                    f"⬇️ Download {filename}",
                    data=content,
                    file_name=filename,
                    mime="text/csv",
                    use_container_width=True
                )
        st.success("Analysis completed successfully.")

    except Exception as exc:
        st.error(f"Could not process this dataset: {exc}")
        st.exception(exc)
else:
    st.info("Upload your Excel dataset to begin.")
    st.markdown(
        "**Expected dataset:** the marketing campaign customer dataset in Excel "
        "format. Common columns include `Income`, `Year_Birth`, `Dt_Customer`, "
        "`Mnt*`, `NumWebPurchases`, `Education`, and `Marital_Status`."
    )

st.divider()
st.caption("Marketing Campaign Customer Segmentation | K-Means is the primary model")
