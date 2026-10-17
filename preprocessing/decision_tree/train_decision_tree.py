import mlflow
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def main():
    # 1. Načítanie vyextrahovaných dát (z tvojho predchádzajúceho behu)
    # Cestu upravíš podľa toho, z ktorého run_id to budeš sťahovať
    features_csv = "outputs/bone_fibres_uniform/descriptors_full_optimized.csv"
    df_tiles = pd.read_csv(features_csv)
    
    # 2. Načítanie metadát s "fibrosis" labels (odtiaľto vezmeme Y)
    # Nahraď správnou cestou k tvojej tabuľke
    metadata_csv = "cesta/k/metadata.csv" 
    df_meta = pd.read_csv(metadata_csv)

    # 3. AGREGÁCIA: Z dlaždíc spravíme sklíčka (Slide-level features)
    df_slides_features = df_tiles.groupby('slide_id').agg({
        'fiber_ratio': ['mean', 'max', 'std'],
        'skeleton_length': ['mean', 'max'],
        'intersections': ['mean', 'max'],
        'max_component_size': ['max'],
        'median_component_size': ['mean']
    }).reset_index()
    
    # Sploštenie názvov stĺpcov (napr. z fiber_ratio_mean na fiber_ratio_mean)
    df_slides_features.columns = ['_'.join(col).strip('_') for col in df_slides_features.columns.values]

    # 4. Spojenie s labelmi
    df_final = pd.merge(df_slides_features, df_meta[['slide_id', 'fibrosis']], on='slide_id', how='inner')
    
    # Rozdelenie na Features (X) a Target (y)
    X = df_final.drop(columns=['slide_id', 'fibrosis'])
    y = df_final['fibrosis']

    # Rozdelenie na trénovaciu a testovaciu množinu (80:20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Start MLflow run
    with mlflow.start_run(run_name="Decision Tree Fibrosis"):
        
        # 5. Inicializácia a trénovanie modelu
        # max_depth=3 alebo 4 je ideálna, aby bol strom pochopiteľný pre lekára a nepreučil sa
        clf = DecisionTreeClassifier(max_depth=3, random_state=42, class_weight='balanced')
        clf.fit(X_train, y_train)

        # 6. Predikcie a Metriky
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        
        # Logovanie parametrov a metrík
        mlflow.log_param("max_depth", 3)
        mlflow.log_metric("accuracy", acc)
        
        print(f"Accuracy: {acc:.2f}")
        print("\nClassification Report:\n", classification_report(y_test, y_pred))

        # 7. VIZUALIZÁCIA ROZHODOVACIEHO STROMU
        plt.figure(figsize=(20, 10))
        plot_tree(clf, 
                  feature_names=X.columns, 
                  class_names=[str(c) for c in clf.classes_], 
                  filled=True, rounded=True, fontsize=10)
        
        tree_path = "decision_tree_visualization.png"
        plt.savefig(tree_path, bbox_inches='tight', dpi=300)
        
        # Uloženie obrázku stromu a samotného modelu do MLflow
        mlflow.log_artifact(tree_path)
        mlflow.sklearn.log_model(clf, "decision_tree_model")
        print(f"\nModel a vizualizácia stromu uložené do MLflow.")

if __name__ == "__main__":
    main()