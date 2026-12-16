#coding:utf8

import numpy as np
import pandas as pd
import scipy
import scipy.stats

def ouvrirUnFichier(nom):
    with open(nom, "r", encoding = "utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu

def tableauDeContingence(nom, donnees):
    indexValeurs = {}
    for element in range(0,len(nom)):
        indexValeurs.update({element: nom[element]})
    return pd.DataFrame(donnees).rename(index = indexValeurs)

def sommeDesColonnes(tableau):
    colonne = list(tableau.head(0))
    sommeColonne = []
    for element in colonne:
        sommeColonne.append(tableau[element].sum())
    return sommeColonne

def sommeDesLignes(tableau):
    colonne = list(tableau.head(0))
    sommeLigne = []
    for element1 in range(0,len(tableau)):
        ligne = []
        for element2 in range(0,len(colonne)):
            ligne.append(tableau.iloc[element1, element2])
        sommeLigne.append(np.sum(list(ligne)))
    return sommeLigne

# Source des données : https://www.data.gouv.fr/datasets/election-presidentielle-des-10-et-24-avril-2022-resultats-definitifs-du-1er-tour/
data = pd.DataFrame(ouvrirUnFichier("./data/resultats-elections-presidentielles-2022-1er-tour.csv"))
# print(data)

# "Code_du_département"
# "Libellé_du_département"
# "Inscrits"
# "Abstentions"
# "Votants"
# "Blancs"
# "Nuls"
# "Exprimés"
# "Nathalie_ARTHAUD"
# "Fabien_ROUSSEL"
# "Emmanuel_MACRON"
# "Jean_LASSALLE"
# "Marine_LE_PEN"
# "Éric_ZEMMOUR"
# "Jean_Luc_MÉLENCHON"
# "Anne_HIDALGO"
# "Yannick_JADOT"
# "Valérie_PÉCRESSE"
# "Philippe_POUTOU"
# "Nicolas_DUPONT_AIGNAN"

# Création du tableau de contingence
# Contrairement à l'usage, vous ne devez pas créer de tableau croisé dynamique, puisque le fichier est déjà un tableau de contingence
nomdescolonnes = ["Libellé_du_département", "Nathalie_ARTHAUD", "Fabien_ROUSSEL", "Emmanuel_MACRON", "Jean_LASSALLE", "Marine_LE_PEN", "Éric_ZEMMOUR", "Jean_Luc_MÉLENCHON", "Anne_HIDALGO", "Yannick_JADOT", "Valérie_PÉCRESSE", "Philippe_POUTOU", "Nicolas_DUPONT_AIGNAN"]
# print(nomdescolonnes)
dictionnaire = {}
for element in range(1, len(nomdescolonnes)):
    dictionnaire[nomdescolonnes[element]] = data[nomdescolonnes[element]]
tableauDeContingence = tableauDeContingence(data[nomdescolonnes[0]], dictionnaire)
# print(tableauDeContingence)

# Question 1
print("Question 1")
# Calculer les marges

# Marges des colonnes : total de voix de chaque candidat, tous départements confondus
margesColonnes = sommeDesColonnes(tableauDeContingence)
print("Marges des colonnes :", [int(m) for m in margesColonnes])

# Marges des lignes : total de voix pour les candidats dans chaque département
margesLignes = sommeDesLignes(tableauDeContingence)
print("Marges des lignes :", [int(m) for m in margesLignes])

# Question 2
print("Question 2")

# Total des marges des colonnes : somme des voix de tous les candidats
totalColonnes = np.sum(margesColonnes)

# Total des marges des lignes : somme des voix de tous les départements
totalLignes = np.sum(margesLignes)

print("Total des marges des colonnes :", totalColonnes)
print("Total des marges des lignes   :", totalLignes)

# Condition : les deux totaux comptent les mêmes voix, ils doivent être identiques
if totalColonnes == totalLignes:
    print("Les deux totaux sont identiques : le tableau est cohérent.")
else:
    print("Attention : les deux totaux sont différents, il y a une erreur.")

# Question 3
print("Question 3")
# Faire le test du chi2 avec les outils Scipy.stats

# chi2_contingency renvoie : la statistique du chi2, la p-value, les degrés de liberté
# et le tableau des effectifs théoriques (ceux attendus en cas d'indépendance)
resultatChi2 = scipy.stats.chi2_contingency(tableauDeContingence)
chi2 = resultatChi2[0]
pvalue = resultatChi2[1]
degresDeLiberte = resultatChi2[2]
effectifsTheoriques = resultatChi2[3]

print("Chi2 :", chi2)
print("p-value :", pvalue)
print("Degrés de liberté :", degresDeLiberte)

# H0 : le département et le candidat choisi sont indépendants
# Si la p-value est inférieure à 0,05, on rejette H0 : il existe une liaison
if pvalue < 0.05:
    print("On rejette H0 : il existe une liaison entre le département et le vote.")
else:
    print("On ne peut pas rejeter H0 : pas de liaison démontrée.")

# Question 4
print("Question 4")

# Intensité de liaison de Pearson : phi2 = chi2 / n
# chi2 vient de la question 3, n est l'effectif total (nombre total de voix, question 2)
n = totalColonnes
phi2 = chi2 / n

print("Effectif total n :", n)
print("phi2 de Pearson :", phi2)

# Question bonus
print("Question bonus")

# Partie 1 : l'ANOVA
print("Partie 1 : l'ANOVA")

# ANOVA sur le fichier des 100 échantillons
echantillons = ouvrirUnFichier("./data/Echantillonnage-100-Echantillons.csv")
print(echantillons.head())

# On affiche la moyenne de chaque colonne (chaque "modalité" du facteur)
print("Moyennes :")
print(echantillons.mean())

# Test F de Fisher (analyse de la variance à simple entrée)
# H0 : les moyennes de "Pour", "Contre" et "Sans opinion" sont égales
# Si la p-value est inférieure à 0,05, on rejette H0 : les moyennes diffèrent
anova = scipy.stats.f_oneway(echantillons["Pour"], echantillons["Contre"], echantillons["Sans opinion"])
print("ANOVA : F =", anova[0])
print("ANOVA : p-value =", anova[1])

if anova[1] < 0.05:
    print("On rejette H0 : les moyennes ne sont pas toutes égales.")
else:
    print("On ne peut pas rejeter H0 : pas de différence démontrée.")

# Partie 2 : l'A.F.C.
print("Partie 2 : l'A.F.C.")

# A.F.C. sur le tableau de contingence des élections
T = tableauDeContingence.values.astype(float)
total = T.sum()

# Fréquences, puis marges des lignes (r) et des colonnes (c)
P = T / total
r = P.sum(axis=1)
c = P.sum(axis=0)

# Écart à l'indépendance, pondéré (distance du chi2)
S = (P - np.outer(r, c)) / np.sqrt(np.outer(r, c))

# Décomposition en axes (SVD) : chaque axe explique une part de l'inertie
U, valeursSingulieres, Vt = np.linalg.svd(S, full_matrices=False)
inertie = valeursSingulieres ** 2
pourcentages = inertie / inertie.sum() * 100
print("Inertie totale (égale à phi2) :", inertie.sum())
print("Part d'inertie des axes 1 et 2 (%) :", pourcentages[0], pourcentages[1])

# Coordonnées des candidats (colonnes) sur les axes 1 et 2
coordColonnes = (Vt.T * valeursSingulieres) / np.sqrt(c)[:, None]
for i in range(len(c)):
    print(tableauDeContingence.columns[i], round(coordColonnes[i, 0], 3), round(coordColonnes[i, 1], 3))

# Coordonnées des départements (lignes) sur les axes 1 et 2
coordLignes = (U * valeursSingulieres) / np.sqrt(r)[:, None]
noms = list(tableauDeContingence.index)
ordre = np.argsort(coordLignes[:, 0])
print("Axe 1, départements les plus négatifs :", [noms[i] for i in ordre[:4]])
print("Axe 1, départements les plus positifs :", [noms[i] for i in ordre[-4:]])
ordre2 = np.argsort(coordLignes[:, 1])
print("Axe 2, départements les plus négatifs :", [noms[i] for i in ordre2[:4]])
print("Axe 2, départements les plus positifs :", [noms[i] for i in ordre2[-4:]])

