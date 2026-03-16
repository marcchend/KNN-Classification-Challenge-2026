import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =============================================
# 1. CHARGEMENT DES DONNÉES
# =============================================
print("="*60)
print("1. CHARGEMENT DES DONNÉES")
print("="*60)

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
sample_submission = pd.read_csv('sample_submission.csv')

print(f"Dimensions de train: {train.shape}")
print(f"Dimensions de test: {test.shape}")
print(f"Dimensions de sample_submission: {sample_submission.shape}")

print("\nColonnes dans train :", train.columns.tolist())
print("Colonnes dans test :", test.columns.tolist())
print("Colonnes dans sample_submission :", sample_submission.columns.tolist())

# Vérification des valeurs manquantes
print("\nValeurs manquantes dans train :")
print(train.isnull().sum())
print("\nValeurs manquantes dans test :")
print(test.isnull().sum())

features = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7']

# Conversion en float
for col in features:
    train[col] = pd.to_numeric(train[col], errors='coerce')
    test[col] = pd.to_numeric(test[col], errors='coerce')

X_train = train[features].values.astype(float)
y_train = train['Label'].values
X_test = test[features].values.astype(float)

print(f"\nX_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}")

# =============================================
# 2. NORMALISATION
# =============================================
print("\n" + "="*60)
print("2. NORMALISATION")
print("="*60)

means = np.mean(X_train, axis=0)
stds = np.std(X_train, axis=0)
stds[stds == 0] = 1

X_train_scaled = (X_train - means) / stds
X_test_scaled = (X_test - means) / stds

print("Normalisation terminée")

# =============================================
# 3. FONCTIONS DE DISTANCE
# =============================================
print("\n" + "="*60)
print("3. FONCTIONS DE DISTANCE")
print("="*60)

def distance_euclidienne(a, b):
    """Distance euclidienne (L2)"""
    return np.sqrt(np.sum((a - b) ** 2))

def distance_manhattan(a, b):
    """Distance Manhattan (L1)"""
    return np.sum(np.abs(a - b))

def distance_minkowski(a, b, p=3):
    """Distance de Minkowski avec p=3"""
    return np.sum(np.abs(a - b) ** p) ** (1/p)

# Dictionnaire des distances pour faciliter les tests
distances = {
    'Euclidienne': distance_euclidienne,
    'Manhattan': distance_manhattan,
    'Minkowski (p=3)': lambda a, b: distance_minkowski(a, b, 3)
}

print("3 distances définies")

# =============================================
# 4. FONCTIONS DE PRÉDICTION
# =============================================
print("\n" + "="*60)
print("4. FONCTIONS DE PRÉDICTION")
print("="*60)

def predict_one_point(point, X_train, y_train, k, distance_func):
    """Prédiction simple (vote majoritaire)"""
    distances = [distance_func(point, x) for x in X_train]
    k_indices = np.argsort(distances)[:k]
    k_labels = y_train[k_indices]
    unique, counts = np.unique(k_labels, return_counts=True)
    return unique[np.argmax(counts)]

def predict_one_point_weighted(point, X_train, y_train, k, distance_func):
    """Prédiction avec pondération par l'inverse de la distance"""
    distances = [distance_func(point, x) for x in X_train]
    k_indices = np.argsort(distances)[:k]
    k_distances = np.array([distances[i] for i in k_indices])
    k_labels = y_train[k_indices]
    
    # Éviter la division par zéro
    k_distances = np.where(k_distances == 0, 0.001, k_distances)
    weights = 1 / k_distances
    
    # Vote pondéré
    unique_labels = np.unique(k_labels)
    weighted_votes = {}
    for label in unique_labels:
        mask = (k_labels == label)
        weighted_votes[label] = np.sum(weights[mask])
    
    return max(weighted_votes, key=weighted_votes.get)

print("Fonctions de prédiction définies")

# =============================================
# 5. VALIDATION CROISÉE MANUELLE
# =============================================
print("\n" + "="*60)
print("5. VALIDATION CROISÉE 5-FOLD")
print("="*60)

def cross_validation(X, y, k_values, distance_func, use_weighted=False, n_folds=5):
    """
    Validation croisée manuelle sans sklearn
    """
    # Création des folds
    indices = np.arange(len(X))
    np.random.seed(42)  # Pour reproductibilité
    np.random.shuffle(indices)
    
    fold_size = len(X) // n_folds
    folds = []
    
    for i in range(n_folds):
        start = i * fold_size
        end = (i + 1) * fold_size if i < n_folds - 1 else len(X)
        val_idx = indices[start:end]
        train_idx = np.concatenate([indices[:start], indices[end:]])
        folds.append((train_idx, val_idx))
    
    # Test pour chaque valeur de k
    results = {}
    
    for k in k_values:
        fold_scores = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            X_train_fold = X[train_idx]
            y_train_fold = y[train_idx]
            X_val_fold = X[val_idx]
            y_val_fold = y[val_idx]
            
            predictions = []
            for point in X_val_fold:
                if use_weighted:
                    pred = predict_one_point_weighted(point, X_train_fold, y_train_fold, k, distance_func)
                else:
                    pred = predict_one_point(point, X_train_fold, y_train_fold, k, distance_func)
                predictions.append(pred)
            
            accuracy = np.mean(np.array(predictions) == y_val_fold)
            fold_scores.append(accuracy)
        
        results[k] = {
            'mean': np.mean(fold_scores),
            'std': np.std(fold_scores),
            'scores': fold_scores
        }
    
    return results

# =============================================
# 6. TEST DES DIFFÉRENTES DISTANCES
# =============================================
print("\n" + "="*60)
print("6. COMPARAISON DES DISTANCES")
print("="*60)

k_fixe = 5  # On fixe k=5 pour comparer les distances
k_test = [k_fixe]

print(f"Validation croisée avec k={k_fixe}:")
print("-" * 50)

best_distance_name = None
best_distance_score = 0
best_distance_func = None

for name, dist_func in distances.items():
    results = cross_validation(X_train_scaled, y_train, k_test, dist_func, use_weighted=False)
    score = results[k_fixe]['mean']
    std = results[k_fixe]['std']
    print(f"{name:15} → Accuracy: {score:.4f} ± {std:.4f}")
    
    if score > best_distance_score:
        best_distance_score = score
        best_distance_name = name
        best_distance_func = dist_func

print(f"\n✅ Meilleure distance: {best_distance_name} ({best_distance_score:.4f})")

# On garde la meilleure distance pour la suite
distance_choisie = best_distance_func
distance_nom = best_distance_name

# =============================================
# 7. RECHERCHE DU MEILLEUR k
# =============================================
print("\n" + "="*60)
print(f"7. RECHERCHE DU MEILLEUR k (distance = {distance_nom})")
print("="*60)

k_values = [1, 3, 5, 7, 9, 11, 13, 15]
results_k = cross_validation(X_train_scaled, y_train, k_values, distance_choisie, use_weighted=False)

print("Résultats de la validation croisée:")
print("-" * 50)
print("  k   |  Accuracy  |  Écart-type")
print("-" * 50)

best_k = 1
best_k_score = 0

for k in k_values:
    score = results_k[k]['mean']
    std = results_k[k]['std']
    print(f"  {k:2d}  |   {score:.4f}   |    {std:.4f}")
    
    if score > best_k_score:
        best_k_score = score
        best_k = k

print("-" * 50)
print(f"\n✅ Meilleur k: {best_k} (accuracy = {best_k_score:.4f})")

# =============================================
# 8. TEST DE LA PONDÉRATION
# =============================================
print("\n" + "="*60)
print("8. TEST DE LA PONDÉRATION")
print("="*60)

print(f"Comparaison pour k={best_k}:")
print("-" * 50)

# Version non pondérée (déjà calculée)
score_normal = results_k[best_k]['mean']
std_normal = results_k[best_k]['std']

# Version pondérée
results_weighted = cross_validation(X_train_scaled, y_train, [best_k], distance_choisie, use_weighted=True)
score_weighted = results_weighted[best_k]['mean']
std_weighted = results_weighted[best_k]['std']

print(f"Sans pondération:  {score_normal:.4f} ± {std_normal:.4f}")
print(f"Avec pondération:  {score_weighted:.4f} ± {std_weighted:.4f}")

if score_weighted > score_normal:
    print("✅ La pondération améliore le score")
    use_weighted = True
else:
    print("ℹ️ La pondération n'apporte pas d'amélioration")
    use_weighted = False

# =============================================
# 9. GESTION DES OUTLIERS
# =============================================
print("\n" + "="*60)
print("9. GESTION DES OUTLIERS")
print("="*60)

def detect_outliers(X, y, threshold=2.5):
    """
    Détecte les outliers : points trop loin du centre de leur classe
    """
    outliers_mask = np.zeros(len(X), dtype=bool)
    
    for classe in np.unique(y):
        indices = np.where(y == classe)[0]
        X_classe = X[indices]
        
        # Centre de la classe
        centre = np.mean(X_classe, axis=0)
        
        # Distances au centre (Manhattan)
        distances = np.array([np.sum(np.abs(p - centre)) for p in X_classe])
        
        # Statistiques
        dist_moyenne = np.mean(distances)
        dist_ecart = np.std(distances)
        seuil = dist_moyenne + threshold * dist_ecart
        
        # Marquage des outliers
        outliers_indices = indices[distances > seuil]
        outliers_mask[outliers_indices] = True
    
    return outliers_mask

# Détection des outliers
outliers_mask = detect_outliers(X_train_scaled, y_train, threshold=2.5)
nb_outliers = np.sum(outliers_mask)
print(f"Outliers détectés: {nb_outliers} / {len(X_train)} ({nb_outliers/len(X_train)*100:.2f}%)")

# STRATÉGIE 2: Correction des outliers
X_train_corrected = X_train_scaled.copy()

for classe in np.unique(y_train):
    # Points normaux de cette classe
    indices_normaux = np.where((y_train == classe) & (~outliers_mask))[0]
    if len(indices_normaux) > 0:
        centre = np.mean(X_train_scaled[indices_normaux], axis=0)
        
        # Correction des outliers
        indices_outliers = np.where((y_train == classe) & outliers_mask)[0]
        for idx in indices_outliers:
            X_train_corrected[idx] = centre

print(f"✅ {nb_outliers} outliers corrigés (remplacés par le centre de leur classe)")

# Évaluation après correction
print("\nÉvaluation après correction des outliers:")
results_corrected = cross_validation(X_train_corrected, y_train, [best_k], distance_choisie, use_weighted=False)
score_corrected = results_corrected[best_k]['mean']
std_corrected = results_corrected[best_k]['std']

print(f"Avant correction: {score_normal:.4f} ± {std_normal:.4f}")
print(f"Après correction: {score_corrected:.4f} ± {std_corrected:.4f}")

if score_corrected > score_normal:
    print(f"✅ Amélioration de +{score_corrected - score_normal:.6f}")
    # On garde les données corrigées
    X_train_final = X_train_corrected
else:
    print("ℹ️ Pas d'amélioration, on garde les données originales")
    X_train_final = X_train_scaled

# =============================================
# 10. PRÉDICTIONS FINALES
# =============================================
print("\n" + "="*60)
print("10. PRÉDICTIONS FINALES")
print("="*60)

# Choix de la fonction de prédiction
if use_weighted and score_weighted > score_normal:
    predict_func = predict_one_point_weighted
    print("Utilisation de la version pondérée")
else:
    predict_func = predict_one_point
    print("Utilisation de la version simple")

print(f"k = {best_k}")
print(f"Distance = {distance_nom}")

predictions = []
for i, point in enumerate(X_test_scaled):
    if i % 500 == 0 and i > 0:
        print(f"  Progression: {i}/{len(X_test_scaled)}")
    pred = predict_func(point, X_train_final, y_train, best_k, distance_choisie)
    predictions.append(pred)

predictions = np.array(predictions)

print(f"\nDistribution des prédictions:")
for classe in range(4):
    count = np.sum(predictions == classe)
    print(f"  Classe {classe}: {count} ({count/len(predictions)*100:.1f}%)")

# =============================================
# 11. CRÉATION DU FICHIER DE SOUMISSION
# =============================================
print("\n" + "="*60)
print("11. CRÉATION DU FICHIER DE SOUMISSION")
print("="*60)

submission = pd.DataFrame({
    'Id': test['Id'],
    'Label': predictions
})

filename = f"knn_optimise_k{best_k}_{distance_nom.replace(' ', '_')}.csv"
submission.to_csv(filename, index=False)

print(f"\n✅ Fichier '{filename}' créé avec succès!")
print(f"Nombre total de prédictions: {len(submission)}")
print(f"Valeurs uniques: {submission['Label'].unique()}")
print(f"Distribution: {np.bincount(predictions)}")

# =============================================
# 12. RÉSUMÉ DES OPTIMISATIONS
# =============================================
print("\n" + "="*60)
print("12. RÉSUMÉ DES OPTIMISATIONS")
print("="*60)
print(f"""
RÉSUMÉ:

1. Distance choisie: {distance_nom} (accuracy initiale: {best_distance_score:.4f})

2. Meilleur k trouvé: {best_k} (accuracy: {best_k_score:.4f})

3. Pondération: {'✓ Active' if use_weighted else '✗ Inactive'} 
   (avec: {score_weighted:.4f} / sans: {score_normal:.4f})

4. Outliers: {nb_outliers} corrigés ({nb_outliers/len(X_train)*100:.2f}%)
   (après correction: {score_corrected:.4f} / avant: {score_normal:.4f})

5. Score final estimé: {score_corrected if score_corrected > score_normal else score_normal:.4f}

Fichier généré: {filename}
""")