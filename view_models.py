import joblib
import numpy as np
import os

# Set target directory path
models_dir = "models"

def inspect_joblib_files():
    print("==================================================")
    print("   RETAIL ML PROJECT - JOBLIB MODEL INSPECTOR    ")
    print("==================================================")
    
    # 1. Product Names List
    product_names_path = os.path.join(models_dir, "product_names.joblib")
    if os.path.exists(product_names_path):
        print(f"\n[+] Loading: {product_names_path}")
        product_names = joblib.load(product_names_path)
        print(f"    - Type: {type(product_names)}")
        print(f"    - Total items: {len(product_names)}")
        print(f"    - Sample products (first 10):")
        for i, name in enumerate(product_names[:10]):
            print(f"      {i+1}. {name}")
    else:
        print(f"\n[-] File not found: {product_names_path}")

    # 2. StandardScaler
    scaler_path = os.path.join(models_dir, "scaler.joblib")
    if os.path.exists(scaler_path):
        print(f"\n[+] Loading: {scaler_path}")
        scaler = joblib.load(scaler_path)
        print(f"    - Type: {type(scaler)}")
        if hasattr(scaler, 'mean_'):
            print(f"    - Mean values: {scaler.mean_}")
            print(f"    - Scale values: {scaler.scale_}")
    else:
        print(f"\n[-] File not found: {scaler_path}")

    # 3. KMeans Model
    kmeans_path = os.path.join(models_dir, "kmeans_model.joblib")
    if os.path.exists(kmeans_path):
        print(f"\n[+] Loading: {kmeans_path}")
        kmeans = joblib.load(kmeans_path)
        print(f"    - Type: {type(kmeans)}")
        if hasattr(kmeans, 'n_clusters'):
            print(f"    - Number of clusters: {kmeans.n_clusters}")
            print(f"    - Cluster centers:\n{kmeans.cluster_centers_}")
    else:
        print(f"\n[-] File not found: {kmeans_path}")

    # 4. Similarity Matrix
    similarity_path = os.path.join(models_dir, "similarity_matrix.joblib")
    if os.path.exists(similarity_path):
        print(f"\n[+] Loading: {similarity_path}")
        similarity = joblib.load(similarity_path)
        print(f"    - Type: {type(similarity)}")
        if hasattr(similarity, 'shape'):
            print(f"    - Matrix shape: {similarity.shape}")
            print(f"    - Top 5x5 sub-matrix:\n{similarity[:5, :5]}")
    else:
        print(f"\n[-] File not found: {similarity_path}")

if __name__ == "__main__":
    inspect_joblib_files()
