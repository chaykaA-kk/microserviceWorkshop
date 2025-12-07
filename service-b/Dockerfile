version: "3.9"
services:
  gitea:
    image: gitea/gitea:latest
    container_name: gitea
    environment:
      - USER_UID=1000
      - USER_GID=1000
    volumes:
      - ./gitea/data:/data
    ports:
      - "3000:3000"
      - "222:22"
    restart: unless-stopped
flutter run -d emulator-5554
version: "3.9"
services:
  gitea:
    image: gitea/gitea:latest
    container_name: gitea
    environment:
      - USER_UID=1000
      - USER_GID=1000
    volumes:
      - ./gitea/data:/data
    ports:
      - "3000:3000"
      - "222:22"
    restart: unless-stopped
flutter run -d emulator-5554
version: "3.9"
services:
  gitea:
    image: gitea/gitea:latest
    container_name: gitea
    environment:
      - USER_UID=1000
      - USER_GID=1000
    volumes:
      - ./gitea/data:/data
    ports:
      - "3000:3000"
      - "222:22"
    restart: unless-stopped
flutter run -d emulator-5554
version: "3.9"
services:
  gitea:
    image: gitea/gitea:latest
    container_name: gitea
    environment:
      - USER_UID=1000
      - USER_GID=1000
    volumes:
      - ./gitea/data:/data
    ports:
      - "3000:3000"
      - "222:22"
    restart: unless-stopped
flutter run -d emulator-5554


(1) Apprentissage supervisé

Les données ont déjà une étiquette (ex : Iris → Setosa, Virginica…)

Objectif : prédire une classe ou une valeur.

➡️ Méthodes :

Régression linéaire (prédire une valeur)

SVM

KNN

Arbre de décision

Random Forest

(2) Apprentissage non supervisé

Pas d’étiquette → groupe les données.

➡️ Méthodes :

K-means

PCA

Clustering

(3) Renforcement

L’algorithme apprend par récompenses.

⭐ 2. Régression Linéaire (pour examen)
✨ Objectif

Prédire une variable numérique (prix, salaire, taille…).

📌 Forme du modèle
y = a*x + b

📌 Exemple sklearn
from sklearn.linear_model import LinearRegression  
reg = LinearRegression()
reg.fit(X_train, y_train)
y_pred = reg.predict(X_test)

📌 Évaluation

MSE

RMSE

R² (score d’explication)

⭐ 3. Arbre de Décision (Decision Tree)
✨ Objectif

Classifier en créant des questions successives :

si taille > 3 → aller à gauche

sinon → droite

📌 Exemple sklearn
from sklearn.tree import DecisionTreeClassifier
clf = DecisionTreeClassifier()
clf.fit(X_train, y_train)

📌 Avantages

Très simple à interpréter

Pas besoin de normalisation

📌 Inconvénients

Peut sur-apprendre (overfitting)

⭐ 4. KNN – k Nearest Neighbors
✨ Idée

Pour prédire la classe d’un point :

On regarde ses k voisins les plus proches

On prend la classe majoritaire

📌 Exemple sklearn
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

📌 Choix de k

petit k → bruit élevé

grand k → modèle trop lisse

⭐ 5. SVM – Support Vector Machine
✨ Objectif

Trouver une frontière qui sépare au mieux les classes.

📌 Types de SVM

linéaire → ligne droite

kernel RBF → frontières courbées

📌 Exemple sklearn
from sklearn.svm import SVC
svm = SVC(kernel="linear")
svm.fit(X_train, y_train)

⭐ 6. Matrice de confusion (très important pour examen)

Tableau comparant vraies classes et classes prédites.

📌 Code
from sklearn.metrics import confusion_matrix
print(confusion_matrix(y_test, y_pred))

⭐ 7. Classification Report

Donne :

precision

recall

f1-score

from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))

🎯 Maintenant voici exactement comment faire TON TP SVM + KNN

Je te donne les étapes + le code typique à écrire.

--------------------------------------------------
🧪 PARTIE A : SVM Linéaire — Dataset IRIS
--------------------------------------------------
1. Charger et explorer données
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets

iris = datasets.load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["target"] = iris.target

2. Déclarer X et Y

On prend uniquement les deux premiers attributs :

X = df.iloc[:, :2]
Y = df["target"]

3. Split Train/Test (50%)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.5, random_state=0)

4. Entraîner SVM linéaire
from sklearn.svm import SVC

model = SVC(kernel="linear")
model.fit(X_train, y_train)

5. Score + Matrice de confusion
from sklearn.metrics import confusion_matrix, classification_report

y_pred = model.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print(model.score(X_test, y_test))

6. Rapport de classification
print(classification_report(y_test, y_pred))

7. Visualisation surface de décision

(Ton prof s’attend à ce type de code !)

import numpy as np

# grille
x_min, x_max = X.iloc[:,0].min()-1, X.iloc[:,0].max()+1
y_min, y_max = X.iloc[:,1].min()-1, X.iloc[:,1].max()+1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))

Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X_test.iloc[:,0], X_test.iloc[:,1], c=y_test)
plt.show()

8. Interprétation attendue dans l'examen

➡️ SVM linéaire n’est pas parfait car les classes Iris ne sont pas parfaitement séparables par une ligne droite.

➡️ Pour améliorer :

utiliser kernel RBF

utiliser les 4 caractéristiques

scaler les données

--------------------------------------------------
🧪 PARTIE B : KNN
--------------------------------------------------
1. Modèle KNN (k=3)
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)

2. Matrice de confusion + Accuracy
print(confusion_matrix(y_test, y_pred_knn))
print(knn.score(X_test, y_test))

3. Tester plusieurs k
for k in [1,3,5,7,9]:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    print(k, knn.score(X_test, y_test))

Interpretation (important pour examen)

k trop petit → sensible au bruit

k trop grand → mélange les classes

--------------------------------------------------
🧪 PARTIE C : COMPARAISON SVM vs KNN
--------------------------------------------------
➤ Ce qu’il faut écrire dans l'examen :

✔ KNN marche mieux quand les frontières sont courbées
✔ SVM linéaire marche mieux quand séparation linéaire
✔ Avec seulement 2 attributs → kNN est souvent meilleur
✔ Avec 4 attributs → SVM RBF devient meilleur

🎓 Veux-tu maintenant :

✅ Que je te génère un fichier PDF résumé complet pour réviser ?
OU
✅ Que je te prépare un code complet propre et prêt à copier-coller pour ton examen ?

Dis-moi ce que tu préfères ❤️

Vous avez dit :
quant on etulise chaque model et un exemple
ChatGPT a dit :

Voici un résumé clair et simple :
👉 Quand utiliser chaque modèle (Régression linéaire, Arbre de décision, SVM, KNN)
👉 Avec un exemple réel pour chaque modèle (facile à retenir pour l’examen)

🌟 1. Régression Linéaire
✅ Quand l’utiliser ?

Quand la sortie est un nombre (variable continue).

Quand la relation entre les variables est à peu près linéaire (droite ou plan).

Quand tu veux expliquer l’influence des variables.

❌ Ne pas utiliser si :

La relation est non-linéaire.

Tu as beaucoup de bruit dans les données.

📌 Exemples :

Prédire un salaire en fonction de l’expérience.

Prédire le prix d’une maison avec surface + nombre de pièces.

Prédire la température en fonction du temps.

🌳 2. Arbre de Décision (Decision Tree)
✅ Quand l’utiliser ?

Pour classification ou régression.

Quand tu veux un modèle simple à interpréter.

Quand les données ne sont pas linéaires.

Quand tu veux gérer des données catégoriques + numériques.

❌ Ne pas utiliser si :

Tu as un petit dataset → peut sur-apprendre (overfitting).

📌 Exemples :

Accepter ou refuser un crédit (basé sur revenu, âge…).

Détecter si un email est SPAM.

Diagnostiquer une maladie selon les symptômes.

📘 3. SVM (Support Vector Machine)
👉 Deux cas :
⭐ A → SVM linéaire
✅ Quand l’utiliser ?

Quand les classes peuvent être séparées par une ligne droite.

Dataset propre, peu de bruit.

Nombre de variables moyen ou élevé.

📌 Exemples :

Séparer 2 types de fleurs avec longueur/largeur pétales.

Classification d’images avec données compressées.

Détection fraude simple.

⭐ B → SVM noyau RBF (non linéaire)
✅ Quand l’utiliser ?

Quand les données sont non linéaires.

Quand tu veux une frontière courbée.

Quand tu as des données complexes.

📌 Exemples :

Classification d’Iris avec les 4 attributs (le meilleur cas).

Prédire si un client accepte un prêt (comme dans ton TP).

Reconnaissance d’écriture manuscrite.

👥 4. KNN – K Nearest Neighbors
✅ Quand l’utiliser ?

Dataset petit ou moyen.

Données pas linéaires.

Tu veux un modèle simple et rapide à entraîner.

Tu veux comprendre les relations locales entre les points.

❌ Ne pas utiliser si :

Le dataset est très grand → trop lent.

Les variables n’ont pas la même échelle → très sensible.

📌 Exemples :

Identifier un fruit selon poids, largeur, hauteur.

Recommander un film selon similarité de goûts.

Reconnaître un chiffre écrit à la main.



TPLEKHR:
import pandas as pd
df = pd.read_csv(r"C:\Users\cheima\Iris.csv")
df
empty_cols = df.columns[df.isnull().all()]
count_empty = len(empty_cols)
X = df.iloc[:, [0, 1]].values  
Y = df['Species'].values

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.5, random_state=42)

from sklearn.svm import SVC 
svm_model=SVC(kernel='linear')
svm_model.fit(X_train,y_train)

from sklearn.metrics import accuracy_score

Y_pred_train =svm_model.predict(X_train)
Y_pred_test = svm_model.predict(X_test)

acc_svm_train=accuracy_score(y_train ,Y_pred_train)
acc_svm_test=accuracy_score(y_test,Y_pred_test)

print("Accuracy (train):", acc_svm_train)
print("Accuracy (test):", acc_svm_test)


import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix

# Calcul de la matrice de confusion
conf_matrix = confusion_matrix(y_test, Y_pred_test)

# Tracé avec seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=np.unique(Y), yticklabels=np.unique(Y))
plt.title('Matrice de Confusion - SVM Linéaire')
plt.ylabel('Vraie classe')
plt.xlabel('Classe prédite')
plt.tight_layout()
plt.show()

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Modèle KNN avec k=3
knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_train, y_train)

# Prédictions
Y_pred_knn = knn_model.predict(X_test)

# Accuracy
acc_knn = accuracy_score(y_test, Y_pred_knn)
print("Accuracy (test, k=3):", acc_knn)

# Matrice de confusion
conf_matrix_knn = confusion_matrix(y_test, Y_pred_knn)

# Visualisation
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix_knn, annot=True, fmt='d', cmap='Blues',
            xticklabels=np.unique(Y), yticklabels=np.unique(Y))
plt.title('Matrice de Confusion - KNN (k=3)')
plt.ylabel('Vraie classe')
plt.xlabel('Classe prédite')
plt.tight_layout()
plt.show()

k_values = [1, 3, 5, 7, 9]
accuracies = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    accuracies.append((k, acc))

# Affichage du tableau
print("Tableau des performances :")
print("k\tAccuracy")
for k, acc in accuracies:
    print(f"{k}\t{acc:.2f}")

✔ Delete columns that are entirely empty
df = df.dropna(axis=1, how="all")

✔ Delete columns that are always 0
df = df.loc[:, (df != 0).any(axis=0)]

✔ Delete columns with one unique value
df = df.loc[:, df.nunique() > 1]


✅ FULL DATA CLEANING TEMPLATE (Python + Pandas + Scikit-Learn)
# -----------------------------------------
# 1. Import libraries
# -----------------------------------------
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

# -----------------------------------------
# 2. Load dataset
# -----------------------------------------
df = pd.read_csv("your_file.csv")

# Display first rows
print("🔹 Before cleaning:")
print(df.head())
print(df.info())
print(df.isnull().sum())

✅ 3. Remove useless columns (ID, ZIP, etc.)
cols_to_drop = ["ID", "Zip", "zip", "id"]  # modify based on your dataset
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')

✅ 4. Remove columns that are EMPTY (all values NaN)
df = df.dropna(axis=1, how="all")

✅ 5. Remove columns full of zeros (constant)
df = df.loc[:, (df != 0).any(axis=0)]

✅ 6. Remove columns with ONE unique value
df = df.loc[:, df.nunique() > 1]

✅ 7. Remove duplicated rows
df = df.drop_duplicates()

✅ 8. Fix missing values (choose strategy)
👉 Numerical columns: fill with mean
👉 Categorical columns: fill with mode
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

# Fill numeric NaN with mean
df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

# Fill categorical NaN with most frequent value
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

✅ 9. Encode categorical columns → numbers
encoder = LabelEncoder()

for col in cat_cols:
    df[col] = encoder.fit_transform(df[col])

✅ 10. Normalize features (recommended for SVM, KNN)
scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

⭐ 11. Final display
print("🔹 After cleaning:")
print(df.head())
print(df.info())
print(df.describe())


LINAR OR NOT :
✅ 1️⃣ Visual Test (Easiest and Most Reliable Method)

If you have 2 features, you can plot your data and see the shape.

✔ Linear → classes can be separated by a straight line
✔ Non-linear → you need curves, circles, or more complex shapes
📌 Example (Python)
import matplotlib.pyplot as plt

plt.scatter(X[:,0], X[:,1], c=y)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

🔍 Interpretation

If groups look like two clouds separated by a line → linear

If points form circles, curves, spirals → non-linear

✅ 2️⃣ Check if a linear model performs well

This is the most practical method:

✔ Train a simple linear model:

Logistic Regression (for classification)

Linear SVM

✔ If accuracy/F1 is high → probably linear
✔ If accuracy is low → probably non-linear
📌 Code example
from sklearn.svm import SVC

linear_model = SVC(kernel="linear")
linear_model.fit(X_train, y_train)
print("Accuracy:", linear_model.score(X_test, y_test))

🔍 Interpretation

Accuracy >= 80% → data is likely linear

Accuracy < 70% → try a nonlinear model (SVM RBF, KNN, Decision Tree)

✅ 3️⃣ Check correlation (for regression)

If you're predicting a NUMBER (regression), use:

df.corr()

✔ If correlation between X and Y is high → linear
✔ If correlation is weak → non-linear
Example:

Corr = 0.9 → linear

Corr = 0.2 → non-linear

🌟 SUMMARY (simple to remember)
How to check?	Linear	Non-linear
Scatter plot	Straight line possible	Circle, curves, spirals
Linear model accuracy	High	Low
Correlation (regression)	High correlation	Low correlation
SVM Linear vs RBF	Linear wins	RBF wins
💡 Examples from your TP
🔸 Iris Dataset (2 features)

Not perfectly separable by a line → Non-linear

🔸 Bank Loan Dataset

Complex relations (income, age, mortgage…)
➡ Non-linear

🔸 Fruit Dataset

Often non-linear, small dataset → KNN works



Choosing the right model is one of the most important steps in Machine Learning.
Here is the simple method used by data scientists to choose the correct algorithm based on the type of data and problem.

I will give you:

✔ A simple decision tree
✔ Clear rules
✔ Examples
✔ A cheat-sheet table

Let’s go 👇

🔥 1. First question: What are you trying to predict?
🎯 A. A NUMBER → Regression

Use:

Model	When to use
Linear Regression	Relationship is linear
Decision Tree Regressor	Non-linear patterns
Random Forest Regressor	Complex data, best accuracy
SVR (SVM regression)	Small dataset, non-linearity

📌 Example: predict salary, temperature, price of house.

🎯 B. A CATEGORY → Classification

Use:

Model	When to use
Logistic Regression	Simple, baseline model
SVM	medium dataset, well-separated classes
KNN	data small + non-linear
Decision Tree	need interpretability
Random Forest	best performance in general
Naive Bayes	text, spam detection

📌 Example: predict spam/not spam, loan accepted?, type of flower.

🔥 2. Second question: Is the relationship linear or non-linear?
👉 If linear:

Use:

Linear Regression

Logistic Regression

SVM Linear

👉 If non-linear:

Use:

KNN

Decision Tree

Random Forest

SVM RBF

Neural Networks

📌 Example of non-linear data:
Points that form circles, spirals, curves.

🔥 3. Third question: Size of your dataset
Dataset size	Best model(s)
Small (< 5,000 rows)	KNN, SVM, Decision Tree
Medium (5k–50k)	SVM RBF, Random Forest
Large (>50k)	Logistic Regression, Random Forest, XGBoost
🔥 4. Fourth question: Dimensionality (number of features)
Features	Best model
Few (2–10)	KNN, SVM, Trees
Medium (10–100)	SVM, Random Forest
High (>1000)	Logistic Regression, Linear SVM
🔥 5. Fifth question: Does the model need to be explainable?
Need interpretation?	Use
YES	Linear Regression, Logistic Regression, Decision Tree
NO	SVM, KNN, Random Forest, Neural Networks