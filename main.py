import pandas as pd
import numpy as np

# =============================================
# CHARGEMENT DES DONNÉES (préparation)
# =============================================
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
sample_submission = pd.read_csv('sample_submission.csv')

print(f"Dimensions de train: {train.shape}")
print(f"Dimensions de test: {test.shape}")
print(f"Dimensions de sample_submission: {sample_submission.shape}")

print("\nColonnes dans train :", train.columns.tolist())
print("Colonnes dans test :", test.columns.tolist())
print("Colonnes dans sample_submission :", sample_submission.columns.tolist())

print("\nValeurs manquantes dans train :")
print(train.isnull().sum())
print("\nValeurs manquantes dans test :")
print(test.isnull().sum())

features = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7']

X_train = train[features].values.astype(float)
y_train = train['Label'].values
X_test = test[features].values.astype(float)

means = np.mean(X_train, axis=0)
stds = np.std(X_train, axis=0)
stds[stds == 0] = 1

X_train_scaled = (X_train - means) / stds
X_test_scaled = (X_test - means) / stds

# =============================================
# ÉTAPE 1 : k-NN BASIQUE avec distance Manhattan
# =============================================
def distance(a, b):
    return np.sum(np.abs(a - b))

def predict_one_point(point, X_train, y_train, k):
    distances = [distance(point, x) for x in X_train]
    k_indices = np.argsort(distances)[:k]
    k_labels = y_train[k_indices]
    unique, counts = np.unique(k_labels, return_counts=True)
    return unique[np.argmax(counts)]

# =============================================
# ÉTAPE 2 : TEST DES MÉTRIQUES (déjà fait en amont)
# =============================================
# Nous avons testé les distances euclidienne, Manhattan et Minkowski
# La distance Manhattan a donné les meilleurs résultats (0.98731)
# Elle est donc utilisée dans tout le code

# =============================================
# ÉTAPE 3 : RECHERCHE DU MEILLEUR k PAR VALIDATION CROISÉE
# =============================================
print("\n" + "="*60)
print("RECHERCHE DU MEILLEUR k")
print("="*60)

def validation_croisee_sequentielle(X, y, k_test, n_folds=5):
    n = len(X)
    fold_size = n // n_folds
    scores = []
    
    for fold in range(n_folds):
        debut = fold * fold_size
        fin = (fold + 1) * fold_size if fold < n_folds-1 else n
        
        val_idx = list(range(debut, fin))
        train_idx = list(range(0, debut)) + list(range(fin, n))
        
        X_train_fold = X[train_idx]
        y_train_fold = y[train_idx]
        X_val_fold = X[val_idx]
        y_val_fold = y[val_idx]
        
        predictions = []
        for point in X_val_fold:
            pred = predict_one_point(point, X_train_fold, y_train_fold, k_test)
            predictions.append(pred)
        
        bonnes = 0
        for i in range(len(predictions)):
            if predictions[i] == y_val_fold[i]:
                bonnes += 1
        score = bonnes / len(predictions)
        scores.append(score)
    
    return np.mean(scores)

k_values = [1, 3, 5, 7, 9, 11, 13, 15]
scores_k = {}

print("Validation croisée 5-fold:")
print("-" * 40)
print("  k   |  Exactitude")
print("-" * 40)

for k in k_values:
    score = validation_croisee_sequentielle(X_train_scaled, y_train, k)
    scores_k[k] = score
    print(f"  {k:2d}  |    {score:.4f}")

meilleur_k = 1
meilleur_score = scores_k[1]

for k in k_values:
    if scores_k[k] > meilleur_score:
        meilleur_score = scores_k[k]
        meilleur_k = k

print("-" * 40)
print(f"\n✅ Meilleur k: {meilleur_k} (exactitude = {meilleur_score:.4f})")

# =============================================
# ÉTAPE 4 : TEST DE LA PONDÉRATION PAR L'INVERSE DE LA DISTANCE
# =============================================
print("\n" + "="*60)
print("TEST DE LA PONDÉRATION")
print("="*60)

def predict_one_point_weighted(point, X_train, y_train, k):
    distances = [distance(point, x) for x in X_train]
    k_indices = np.argsort(distances)[:k]
    
    k_distances = [distances[i] for i in k_indices]
    k_labels = y_train[k_indices]
    
    poids = []
    for d in k_distances:
        if d == 0:
            poids.append(1e6)
        else:
            poids.append(1.0 / d)
    
    classes_uniques = []
    for label in k_labels:
        if label not in classes_uniques:
            classes_uniques.append(label)
    
    meilleure_classe = classes_uniques[0]
    meilleur_poids = 0
    
    for classe in classes_uniques:
        somme = 0
        for i in range(k):
            if k_labels[i] == classe:
                somme += poids[i]
        
        if somme > meilleur_poids:
            meilleur_poids = somme
            meilleure_classe = classe
    
    return meilleure_classe

def validation_ponderee_sequentielle(X, y, k_test, n_folds=5):
    n = len(X)
    fold_size = n // n_folds
    scores = []
    
    for fold in range(n_folds):
        debut = fold * fold_size
        fin = (fold + 1) * fold_size if fold < n_folds-1 else n
        
        val_idx = list(range(debut, fin))
        train_idx = list(range(0, debut)) + list(range(fin, n))
        
        X_train_fold = X[train_idx]
        y_train_fold = y[train_idx]
        X_val_fold = X[val_idx]
        y_val_fold = y[val_idx]
        
        predictions = []
        for point in X_val_fold:
            pred = predict_one_point_weighted(point, X_train_fold, y_train_fold, k_test)
            predictions.append(pred)
        
        bonnes = 0
        for i in range(len(predictions)):
            if predictions[i] == y_val_fold[i]:
                bonnes += 1
        score = bonnes / len(predictions)
        scores.append(score)
    
    return np.mean(scores)

score_pondere = validation_ponderee_sequentielle(X_train_scaled, y_train, meilleur_k)

print(f"Sans pondération:  {meilleur_score:.4f}")
print(f"Avec pondération:  {score_pondere:.4f}")

if score_pondere > meilleur_score:
    print("✅ La pondération améliore le score")
    utiliser_ponderation = True
else:
    print("ℹ️ La pondération n'apporte pas d'amélioration")
    utiliser_ponderation = False

# =============================================
# ÉTAPE 5 : GESTION DES OUTLIERS
# =============================================
print("\n" + "="*60)
print("GESTION DES OUTLIERS")
print("="*60)

def detecter_outliers(X, y, seuil=2.5):
    outliers = np.zeros(len(X), dtype=bool)
    
    for classe in np.unique(y):
        indices_classe = []
        for i in range(len(y)):
            if y[i] == classe:
                indices_classe.append(i)
        
        if len(indices_classe) == 0:
            continue
            
        X_classe = X[indices_classe]
        centre = np.mean(X_classe, axis=0)
        
        distances = []
        for point in X_classe:
            dist = np.sum(np.abs(point - centre))
            distances.append(dist)
        
        dist_moyenne = np.mean(distances)
        dist_ecart = np.std(distances)
        seuil_detection = dist_moyenne + seuil * dist_ecart
        
        for j in range(len(indices_classe)):
            if distances[j] > seuil_detection:
                outliers[indices_classe[j]] = True
    
    return outliers

masque_outliers = detecter_outliers(X_train_scaled, y_train, seuil=2.5)

nb_outliers = 0
for i in range(len(masque_outliers)):
    if masque_outliers[i]:
        nb_outliers += 1

print(f"Outliers détectés: {nb_outliers} / {len(X_train)} ({nb_outliers/len(X_train)*100:.2f}%)")

X_train_corrige = X_train_scaled.copy()

for classe in np.unique(y_train):
    indices_normaux = []
    for i in range(len(y_train)):
        if y_train[i] == classe and not masque_outliers[i]:
            indices_normaux.append(i)
    
    if len(indices_normaux) > 0:
        points_normaux = X_train_scaled[indices_normaux]
        centre = np.mean(points_normaux, axis=0)
        
        for i in range(len(y_train)):
            if y_train[i] == classe and masque_outliers[i]:
                X_train_corrige[i] = centre

print(f"✅ {nb_outliers} outliers corrigés")

score_corrige = validation_croisee_sequentielle(X_train_corrige, y_train, meilleur_k)

print(f"\nAvant correction: {meilleur_score:.4f}")
print(f"Après correction: {score_corrige:.4f}")

if score_corrige > meilleur_score:
    print(f"✅ Amélioration de +{score_corrige - meilleur_score:.6f}")
    X_train_final = X_train_corrige
else:
    print("ℹ️ Pas d'amélioration")
    X_train_final = X_train_scaled

# =============================================
# PRÉDICTIONS FINALES AVEC LA MEILLEURE CONFIGURATION
# =============================================
print("\n" + "="*60)
print("PRÉDICTIONS FINALES")
print("="*60)

k = meilleur_k
print(f"k = {k}")
print(f"Distance = Manhattan")

if utiliser_ponderation and score_pondere > meilleur_score:
    print("Utilisation de la version pondérée")
    predictions = []
    for point in X_test_scaled:
        pred = predict_one_point_weighted(point, X_train_final, y_train, k)
        predictions.append(pred)
else:
    print("Utilisation de la version simple")
    predictions = []
    for point in X_test_scaled:
        pred = predict_one_point(point, X_train_final, y_train, k)
        predictions.append(pred)

predictions = np.array(predictions)

# =============================================
# CRÉATION DU FICHIER DE SOUMISSION
# =============================================
submission = pd.DataFrame({
    'Id': test['Id'],
    'Label': predictions
})

nom_fichier = f"knn_manhattan_k{meilleur_k}.csv"
submission.to_csv(nom_fichier, index=False)

print(f"\n✅ Fichier '{nom_fichier}' créé avec succès!")
print(f"Nombre total de prédictions: {len(submission)}")
print(f"Valeurs uniques: {submission['Label'].unique()}")
print(f"Distribution: {np.bincount(predictions)}")

# =============================================
# RÉSUMÉ DES RÉSULTATS
# =============================================
print("\n" + "="*60)
print("RÉSUMÉ")
print("="*60)
print(f"""
Distance: Manhattan
Meilleur k trouvé: {meilleur_k} (exactitude: {meilleur_score:.4f})
Pondération: {'Active' if utiliser_ponderation else 'Inactive'}
Outliers corrigés: {nb_outliers} ({nb_outliers/len(X_train)*100:.2f}%)
Score final estimé: {score_corrige if score_corrige > meilleur_score else meilleur_score:.4f}
""")