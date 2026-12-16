#coding:utf8

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
import scipy
import scipy.stats
import math

def ouvrirUnFichier(nom):
    with open(nom, "r", encoding = "utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu

# Question 1
print("Question 1")
# On ouvre le fichier temperature.csv avec la fonction ouvrirUnFichier()
temperature = ouvrirUnFichier("data/temperature.csv")

# Question 1 - Premier tiret
print("Question 1 - Premier tiret")
# On exclut la colonne texte "Ville" (iloc[:, 1:]) car une corrélation n'a de sens que sur des variables quantitatives
# La méthode corr() de Pandas calcule par défaut le coefficient de Pearson entre chaque paire de variables
matriceCorrelation = temperature.iloc[:, 1:].corr()
print(matriceCorrelation.round(3))
# Lecture de la matrice :
# - Température/Latitude = -0,87 : très forte corrélation négative, plus on monte vers le nord, plus il fait froid
# - Température/Altitude = -0,49 : corrélation négative modérée, plus on est haut, plus il fait froid
# - Température/Longitude = -0,02 : quasi nulle, prise seule la longitude n'explique rien
# - Altitude/Longitude = 0,46 : les variables explicatives sont un peu liées, mais en dessous de 0,7,
#   donc pas de gros problème de multicolinéarité


# Question 1 - Deuxième tiret
print("Question 1 - Deuxième tiret")
# describe() donne l'effectif, la moyenne, l'écart-type, le minimum, les quartiles et le maximum de chaque variable
print(temperature.describe().round(2))
# Lecture : 33 villes, aucune valeur manquante
# Température moyenne de janvier = -2,4 °C, avec des extrêmes de -17,8 °C à +18,3 °C
# Altitude très asymétrique : moyenne 333 m mais médiane 133 m, la plupart des villes sont proches de la mer
# La longitude est positive car elle est exprimée en degrés Ouest


# Question 1 - Troisième tiret
print("Question 1 - Troisième tiret")
# On isole le champ Ville (les étiquettes des individus)
villes = temperature["Ville"]
# On isole la variable à expliquer (Y) : la température de janvier
Y = temperature["Température_en_janvier"]
# On isole les variables explicatives (X) : les doubles crochets [[...]] permettent de sélectionner plusieurs colonnes
X = temperature[["Latitude", "Longitude", "Altitude"]]


# Question 1 - Quatrième tiret
print("Question 1 - Quatrième tiret")
# statsmodels n'ajoute pas la constante tout seul : on l'ajoute avec add_constant()
# Sans elle, la droite serait forcée de passer par l'origine
Xconst = sm.add_constant(X)
# On définit le modèle des moindres carrés ordinaires (OLS) :
# Y = a0 + a1*Latitude + a2*Longitude + a3*Altitude + erreur
modele = sm.OLS(Y, Xconst)
# fit() estime les coefficients en minimisant la somme des carrés des résidus
resultat = modele.fit()


# Question 1 - Cinquième tiret
print("Question 1 - Cinquième tiret")
# Les paramètres (coefficients) de la régression, constante comprise
print("Coefficients :")
print(resultat.params)
# Le coefficient de détermination R² : part de la variance de Y expliquée par le modèle
print("R² :", resultat.rsquared)
# Le R² ajusté pénalise le nombre de variables explicatives
print("R² ajusté :", resultat.rsquared_adj)
# Les p-values : si elles sont inférieures à 0,05, la variable a un effet significatif (test de Student)
print("P-values :")
print(resultat.pvalues)
# Le résumé complet de la régression
print(resultat.summary())
# On crée l'objet de régression puis on l'ajuste avec fit()
# Pas besoin d'ajouter la constante : sklearn la gère tout seul
regression = LinearRegression()
regression.fit(X, Y)
# coef_ contient les coefficients dans l'ordre : Latitude, Longitude, Altitude
print("Coefficients (coef_) :", regression.coef_)
# intercept_ contient la constante (c'est un attribut, donc sans parenthèses)
print("Constante (intercept_) :", regression.intercept_)
# On retrouve exactement les mêmes valeurs qu'avec statsmodels (même méthode des moindres carrés)


# Question 1 - Sixième tiret
print("Question 1 - Sixième tiret")
# On crée l'objet de régression puis on l'ajuste avec fit()
# Pas besoin d'ajouter la constante : sklearn la gère tout seul
regression = LinearRegression()
regression.fit(X, Y)
# coef_ contient les coefficients dans l'ordre : Latitude, Longitude, Altitude
print("Coefficients (coef_) :", regression.coef_)
# intercept_ contient la constante (c'est un attribut, donc sans parenthèses)
print("Constante (intercept_) :", regression.intercept_)
# On retrouve exactement les mêmes valeurs qu'avec statsmodels (même méthode des moindres carrés)


# Question 1 - Septième tiret
print("Question 1 - Septième tiret")
# Commentaire disponible dans le rapport d'activité en pdf


# Question 2
print("Question 2")

# Question 2 - Premier tiret
print("Question 2 - Premier tiret")
# On ouvre le fichier geomarketing.csv (il est dans le sous-dossier data) : 350 magasins, 68 colonnes
geomarketing = ouvrirUnFichier("data/geomarketing.csv")
print(geomarketing.shape)


# Question 2 - Deuxième tiret (isoler ca et les variables explicatives)
print("Question 2 - Deuxième tiret")

# Liste des variables jugées significatives par l'A.C.P. réalisée au préalable
variablesACP = ["surface_totale", "potentiel_Z20", "nb_primaire_Z10", "nb_primaire_Z20", "nb_gsa_Z10",
                "nb_pharmacie_Z5", "nb_conc2_Z10", "nb_conc2_Z20", "P10_POP_Z15", "P10_MEN_Z10"]
# On isole la variable à expliquer (Y) : le chiffre d'affaires de chaque magasin
ca = geomarketing["ca"]
# On isole les variables explicatives (X) 
Xgeo = geomarketing[variablesACP]
print(Xgeo.shape)
# Remarque : l'énoncé parle de "neuf variables", mais la liste en contient en réalité dix en plus de ca.
# J'ai donc gardé les dix variables de la liste.


# Question 2 - Troisième tiret (la régression avec statsmodels)
print("Question 2 - Troisième tiret")

# Lire les résultats
# Comme à la question 1, statsmodels n'ajoute pas la constante tout seul : on utilise add_constant()
XgeoConst = sm.add_constant(Xgeo)
# On définit le modèle des moindres carrés ordinaires (OLS) puis on l'ajuste avec fit()
resultatGeo = sm.OLS(ca, XgeoConst).fit()

# Les paramètres (coefficients) de la régression, constante comprise
print("Coefficients :")
print(resultatGeo.params)
# Le coefficient de détermination R² : part de la variance du ca expliquée par le modèle
print("R² :", resultatGeo.rsquared)
# Le R² ajusté tient compte du nombre de variables explicatives
print("R² ajusté :", resultatGeo.rsquared_adj)
# Les p-values : si elles sont inférieures à 0,05, la variable a un effet significatif
print("P-values :")
print(resultatGeo.pvalues.round(3))
# La p-value du test de Fisher : le modèle est-il globalement meilleur qu'un modèle sans variable ?
print("P-value du test de Fisher :", resultatGeo.f_pvalue)
# Le résumé complet de la régression
print(resultatGeo.summary())


# Question 2 - Quatrième tiret
print("Question 2 - Quatrième tiret")
# Commentaire disponible dans le rapport d'activité en pdf

# Question Bonus
print("Question Bonus")

# 1. régression avec la totalité des variables
print("Etape 1. Régression avec la totalité des variables")

# On garde toutes les colonnes sauf "enseigne" (du texte, toujours "Big Bazar") et "ca" (la variable à expliquer)
# On obtient 66 variables explicatives pour 350 magasins
XtoutesVariables = geomarketing.drop(columns = ["enseigne", "ca"])
print(XtoutesVariables.shape)
# Même démarche que pour le tiret 2 : constante, modèle OLS, ajustement
resultatTout = sm.OLS(ca, sm.add_constant(XtoutesVariables)).fit()
# Résumé complet de la régression
print(resultatTout.summary())
# On isole les variables significatives au seuil de 5 % (on retire la constante, qui n'est pas une variable)
pvaluesSignificatives = resultatTout.pvalues[resultatTout.pvalues < 0.05].drop("const", errors = "ignore")
print("Variables significatives :")
print(pvaluesSignificatives.round(4))


# 2. tableau comparatif des deux modèles
print("Etape 2. Tableau comparatif des deux modèles")

# On regroupe les indicateurs des deux modèles dans un même tableau pour les comparer
comparaison = pd.DataFrame({
    "Modèle": ["Variables de l'A.C.P.", "Toutes les variables"],
    "Nb de variables": [Xgeo.shape[1], XtoutesVariables.shape[1]],
    "R²": [resultatGeo.rsquared, resultatTout.rsquared],
    "R² ajusté": [resultatGeo.rsquared_adj, resultatTout.rsquared_adj],
    "P-value Fisher": [resultatGeo.f_pvalue, resultatTout.f_pvalue]})
print(comparaison.round(4))

# 3. Commentaire disponible dans le rapport d'activité en pdf
print("Etape 3. Commentaire disponible dans le rapport d'activité en pdf")
