#coding:utf8

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import scipy.stats
import os

def ouvrirUnFichier(nom):
    with open(nom, "r", encoding = "utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu

# Question 1
print("Question 1")
# Visualisation des données
# Pour résoudre le problème posé dans la question 1, il faut utiliser l'opérateur NaN de la bibliothèque Numpy dans une boucle.

# On ouvre le fichier avec la fonction fournie par le professeur (qui utilise la bibliothèque Pandas pour lire le fichier CSV)
donnees = ouvrirUnFichier("data/pib-vs-energie.csv")
print(donnees.shape)

# On sélectionne les deux colonnes demandées (+ le nom du territoire pour s'y retrouver)
colonnes = donnees[["Nom_du_territoire", "PIB_2022", "Utilisation_d_energie_2022"]].copy()

# Certaines colonnes sont lues comme du texte : on force la conversion en nombres
# (ce qui n'est pas convertible devient NaN, c'est-à-dire "valeur manquante")
colonnes["PIB_2022"] = pd.to_numeric(colonnes["PIB_2022"], errors="coerce")
colonnes["Utilisation_d_energie_2022"] = pd.to_numeric(colonnes["Utilisation_d_energie_2022"], errors="coerce")

print(colonnes.head(10))

# Question 2
print("Question 2")

# On crée deux listes vides : elles contiendront seulement les couples complets
energie = []
pib = []

# On parcourt le tableau ligne par ligne, c'est-à-dire territoire par territoire
# len(colonnes) = nombre de territoires (217), donc i va de 0 à 216
for i in range(len(colonnes)):

    # On récupère la consommation d'énergie du territoire numéro i
    x = colonnes["Utilisation_d_energie_2022"].iloc[i]

    # On récupère le PIB du territoire numéro i
    y = colonnes["PIB_2022"].iloc[i]

    # np.isnan(x) vaut True si la valeur est manquante (NaN)
    # "not" inverse : on teste donc que la valeur EXISTE
    # "and" exige que les DEUX valeurs existent en même temps
    # Un territoire sans énergie, sans PIB, ou sans aucune des deux est ignoré
    if not np.isnan(x) and not np.isnan(y):

        # Le couple est complet : on l'ajoute à chaque liste
        energie.append(x)
        pib.append(y)

# On affiche le nombre de territoires avant et après le tri
print("Territoires au départ :", len(colonnes))
print("Couples complets :", len(pib))

# Question 3
print("Question 3")

# Régression linéaire simple : l'énergie (x) explique le PIB (y)
resultat = scipy.stats.linregress(energie, pib)

# Pente de la droite
print("Pente :", resultat.slope)

# Ordonnée à l'origine
print("Ordonnée à l'origine :", resultat.intercept)

# Coefficient de corrélation r
print("Coefficient de corrélation r :", resultat.rvalue)

# Coefficient de détermination r²
print("Coefficient de détermination r² :", resultat.rvalue ** 2)

# p-value
print("p-value :", resultat.pvalue)

# Question 4
print("Question 4")

# Avec Pandas : on transforme les listes en séries, puis on calcule la corrélation
serie_energie = pd.Series(energie)
serie_pib = pd.Series(pib)
print("Corrélation (Pandas) :", serie_energie.corr(serie_pib))

# Avec Scipy : pearsonr renvoie la corrélation r et la p-value
r, p = scipy.stats.pearsonr(energie, pib)
print("Corrélation (Scipy) :", r)

# Question 5
print("Question 5")

# On transforme les listes en tableaux numpy pour pouvoir calculer dessus
x = np.array(energie)
y = np.array(pib)

# On calcule 100 points régulièrement répartis entre le plus petit et le plus grand x
# pour tracer la droite de régression : y = pente * x + ordonnée à l'origine
x_droite = np.linspace(x.min(), x.max(), 100)
y_droite = resultat.slope * x_droite + resultat.intercept

# On crée la figure
plt.figure(figsize=(9, 6))

# Le nuage de points : un point par territoire
plt.scatter(x, y, alpha=0.6, label="Territoires")

# La droite de régression en rouge
plt.plot(x_droite, y_droite, color="red", label="Droite de régression")

# Titres et légendes des axes
plt.xlabel("Consommation énergétique en 2022 (kg équivalent pétrole)")
plt.ylabel("PIB en 2022 (dollars courants)")
plt.title("PIB et consommation énergétique en 2022")
plt.legend()

# On enregistre le graphique dans un fichier image
plt.savefig("regression_2022.png")
print("Graphique enregistré : regression_2022.png")

# Question 6
print("Question 6")

# Question Bonus
print("Question Bonus")

# Organisation des fichiers de sortie :
# un dossier principal, avec un sous-dossier pour les graphiques
# exist_ok=True : pas d'erreur si les dossiers existent déjà
os.makedirs("sortie_bonus/graphiques", exist_ok=True)

# Liste qui contiendra une ligne de résultats par année
resultats_annees = []

# On répète toute l'analyse pour chaque année de 1962 à 2022
# range(1962, 2023) va de 1962 à 2022 inclus (la borne de fin est exclue)
for annee in range(1962, 2023):

    # On fabrique le nom des deux colonnes de l'année, par exemple "PIB_1962"
    nom_pib = "PIB_" + str(annee)
    nom_energie = "Utilisation_d_energie_" + str(annee)

    # On sélectionne les deux colonnes et on force la conversion en nombres
    tableau = donnees[[nom_pib, nom_energie]].copy()
    tableau[nom_pib] = pd.to_numeric(tableau[nom_pib], errors="coerce")
    tableau[nom_energie] = pd.to_numeric(tableau[nom_energie], errors="coerce")

    # Même algorithme que la question 2 : on ne garde que les couples complets
    energie_annee = []
    pib_annee = []
    for i in range(len(tableau)):
        x = tableau[nom_energie].iloc[i]
        y = tableau[nom_pib].iloc[i]
        if not np.isnan(x) and not np.isnan(y):
            energie_annee.append(x)
            pib_annee.append(y)

    # Il faut au moins 3 couples pour qu'une régression ait un sens
    if len(pib_annee) < 3:
        print(annee, ": pas assez de données")
        continue

    # Même calcul que la question 3 : régression linéaire
    res = scipy.stats.linregress(energie_annee, pib_annee)

    # Même calcul que la question 4 : corrélation (c'est res.rvalue)
    # On range les résultats de l'année dans la liste
    resultats_annees.append({
        "annee": annee,
        "nombre_couples": len(pib_annee),
        "pente": res.slope,
        "ordonnee_origine": res.intercept,
        "correlation_r": res.rvalue,
        "r2": res.rvalue ** 2,
        "p_value": res.pvalue
    })

    # Même graphique que la question 5, un fichier par année
    xa = np.array(energie_annee)
    ya = np.array(pib_annee)
    x_droite = np.linspace(xa.min(), xa.max(), 100)
    y_droite = res.slope * x_droite + res.intercept

    plt.figure(figsize=(9, 6))
    plt.scatter(xa, ya, alpha=0.6, label="Territoires")
    plt.plot(x_droite, y_droite, color="red", label="Droite de régression")
    plt.xlabel("Consommation énergétique (kg équivalent pétrole)")
    plt.ylabel("PIB (dollars courants)")
    plt.title("PIB et énergie en " + str(annee))
    plt.legend()
    plt.savefig("sortie_bonus/graphiques/regression_" + str(annee) + ".png")

    # On ferme la figure pour ne pas saturer la mémoire (61 graphiques)
    plt.close()

# On transforme la liste en tableau Pandas et on l'enregistre en fichier CSV
tableau_resultats = pd.DataFrame(resultats_annees)
tableau_resultats.to_csv("sortie_bonus/resultats_par_annee.csv", index=False)

print(tableau_resultats[["annee", "nombre_couples", "correlation_r", "r2"]])
print("Bonus terminé : résultats dans le dossier sortie_bonus")
