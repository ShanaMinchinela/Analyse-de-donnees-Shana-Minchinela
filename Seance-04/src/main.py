#coding:utf8

import pandas as pd
import math
import scipy
import scipy.stats

# C'est la partie la plus importante dans l'analyse de données. D'une part, elle n'est pas simple à comprendre tant mathématiquement que pratiquement. D'autre, elle constitue une application des probabilités. L'idée consiste à comparer une distribution de probabilité (théorique) avec des observations concrètes. De fait, il faut bien connaître les distributions vues dans la séance précédente afin de bien pratiquer cette comparaison. Les probabilités permettent de définir une probabilité critique à partir de laquelle les résultats ne sont pas conformes à la théorie probabiliste.
# Il n'est pas facile de proposer des analyses de données uniquement dans un cadre univarié. Vous utiliserez la statistique inférentielle principalement dans le cadre d'analyses multivariées. La statistique univariée est une statistique descriptive. Bien que les tests y soient possibles, comprendre leur intérêt et leur puissance d'analyse dans un tel cadre peut être déroutant.
# Peu importe dans quelle théorie vous êtes, l'idée de la statistique inférentielle est de vérifier si ce que vous avez trouvé par une méthode de calcul est intelligent ou stupide. Est-ce que l'on peut valider le résultat obtenu ou est-ce que l'incertitude qu'il présente ne permet pas de conclure ? Peu importe également l'outil, à chaque mesure statistique, on vous proposera un test pour vous aider à prendre une décision sur vos résultats. Il faut juste être capable de le lire.

# Par convention, on place les fonctions locales au début du code après les bibliothèques.
def ouvrirUnFichier(nom):
    with open(nom, "r", encoding="utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu

# Question 1 : Théorie de l'échantillonnage (intervalles de fluctuation)
# L'échantillonnage se base sur la répétitivité.
print("Question 1")
print("Résultat sur le calcul d'un intervalle de fluctuation")

# Consigne 1 : chargement du fichier CSV avec la fonction locale
df = ouvrirUnFichier("data/Echantillonnage-100-Echantillons.csv")
print(df.head())

# Consigne 2 : calculer la moyenne de chaque colonne avec round()
moy_pour = round(df["Pour"].mean())
moy_contre = round(df["Contre"].mean())
moy_sans = round(df["Sans opinion"].mean())

print("Etape 1 : Moyenne des colonnes (arrondies à l'entier)")
print(f"Moyenne Pour : {moy_pour}")
print(f"Moyenne Contre : {moy_contre}")
print(f"Moyenne Sans opinion : {moy_sans}")

# Consigne 3 : calcul des frequences de la population mere et des echantillons
# Calcul frequence pour la population mère
total_mere = 852 + 911 + 422 # egal a 2185
freq_pour_mere = round(852 / total_mere, 2)
freq_contre_mere = round(911 / total_mere, 2)
freq_sans_mere = round(422 / total_mere, 2)
# Calcul frequence pour les echantillons
somme_moyennes = moy_pour + moy_contre + moy_sans
freq_pour_echantillon = round(moy_pour / somme_moyennes, 2)
freq_contre_echantillon = round(moy_contre / somme_moyennes, 2)
freq_sans_echantillon = round(moy_sans / somme_moyennes, 2)

print("Etape 2 : Fréquences de la population mère et des échantillons (arrondies à 2 décimales)")
print(f"Population mère Pour : {freq_pour_mere}")
print(f"Population mère Contre : {freq_contre_mere}")
print(f"Population mère Sans opinion : {freq_sans_mere}")
print(f"Échantillon Pour : {freq_pour_echantillon}")
print(f"Échantillon Contre : {freq_contre_echantillon}")
print(f"Échantillon Sans opinion : {freq_sans_echantillon}")

# Consigne 4 : calcul de l'intervalle de fluctuation des fréquences à 95%
zC = 1.96 # valeur critique pour un intervalle de fluctuation à 95%
n = somme_moyennes # taille de l'échantillon

def intervalle_fluctuation(p, n, zC): # p = fréquence de la population mère, n = taille de l'échantillon, zC = valeur critique
    ecart_type = math.sqrt((p * (1 - p)) / n)
    marge = zC * ecart_type
    borne_inf = round(p - marge, 2)
    borne_sup = round(p + marge, 2)
    return (borne_inf, borne_sup)

intervalle_pour = intervalle_fluctuation(freq_pour_mere, n, zC)
intervalle_contre = intervalle_fluctuation(freq_contre_mere, n, zC)
intervalle_sans = intervalle_fluctuation(freq_sans_mere, n, zC)

print("Etape 3 : Intervalle de fluctuation des fréquences à 95%")
print(f"Intervalle Pour : {intervalle_pour}")
print(f"Intervalle Contre : {intervalle_contre}")
print(f"Intervalle Sans opinion : {intervalle_sans}")

# Question 2 : Théorie de l'estimation (intervalles de confiance)
#L'estimation se base sur l'effectif.
print("Question 2")
print("Résultat sur le calcul d'un intervalle de confiance")

# Consigne 1 : prendre le premier échantillon et le convertir en liste
ligne0 = list(df.iloc[0])  # iloc[0] = première ligne ; list() la transforme en une liste Python
print("Première ligne :", ligne0) # affiche la liste [395, 396, 209]

# Consigne 2 : calculer la somme de la ligne (taille de l'échantillon)
n_ech0 = sum(ligne0)  # additionner les trois nombres de la liste
print("Effectif total :", n_ech0)  # afficher la taille de l'échantillon : 1000

# Consigne 3 : calculer les fréquences de cet échantillon
effectif_pour = 395
effectif_contre = 396 
effectif_sans = 209

freq_pour_ech = effectif_pour / n_ech0  # fréquence "Pour" de l'échantillon
freq_contre_ech = effectif_contre / n_ech0  # fréquence "Contre" de l'échantillon
freq_sans_ech = effectif_sans / n_ech0  # fréquence "Sans opinion" de l'échantillon

print("Fréquence Pour :", round(freq_pour_ech, 2))  # attendu : 0.4
print("Fréquence Contre :", round(freq_contre_ech, 2))  # attendu : 0.4
print("Fréquence Sans opinion :", round(freq_sans_ech, 2))  # attendu : 0.21

# Consigne 4 : calculer l'intervalle de confiance de chaque opinion
marge_ech0 = 1 / math.sqrt(n_ech0) # calculer la marge d'erreur de l'intervalle de confiance

ic_pour = (round(freq_pour_ech - marge_ech0, 2), round(freq_pour_ech + marge_ech0, 2))  # définir borne inférieure, borne supérieure
ic_contre = (round(freq_contre_ech - marge_ech0, 2), round(freq_contre_ech + marge_ech0, 2))
ic_sans = (round(freq_sans_ech - marge_ech0, 2), round(freq_sans_ech + marge_ech0, 2))

print("Intervalle de confiance Pour :", ic_pour)  # attendu : (0.36, 0.43)
print("Intervalle de confiance Contre :", ic_contre)  # attendu : (0.36, 0.43)
print("Intervalle de confiance Sans opinion :", ic_sans)  # attendu : (0.18, 0.24)

# Consigne 5 : vérifier avec plusieurs échantillons (5 premières lignes du tableau)
print("vérifier avec les 5 premières lignes du tableau")
for i in range(5):  # i prendra successivement les valeurs 0, 1, 2, 3, 4
    ech = list(df.iloc[i])  # l'échantillon numéro i est converti en liste
    n_i = sum(ech)  # taille de cet échantillon
    marge_i = 1 / math.sqrt(n_i)  # marge d'erreur de l'intervalle de confiance

    f_pour = ech[0] / n_i  # fréquence "Pour" de cet échantillon
    f_contre = ech[1] / n_i  # fréquence "Contre" de cet échantillon
    f_sans = ech[2] / n_i  # fréquence "Sans opinion" de cet échantillon

    # True si la fréquence de la population mère est dans l'intervalle de confiance, sinon False
    pour_ok = f_pour - marge_i <= freq_pour_mere <= f_pour + marge_i
    contre_ok = f_contre - marge_i <= freq_contre_mere <= f_contre + marge_i
    sans_ok = f_sans - marge_i <= freq_sans_mere <= f_sans + marge_i

    print("Échantillon", i, ": Pour", pour_ok, "| Contre", contre_ok, "| Sans opinion", sans_ok)


# Question 3 : Théorie de la décision (tests d'hypothèse)
# La décision se base sur la notion de risques alpha et bêta.
# Comme à la séance précédente, l'ensemble des tests se trouve au lien : https://docs.scipy.org/doc/scipy/reference/stats.html
print("Question 3")
print("Théorie de la décision")

# Consigne 1 : charger les deux fichiers CSV en utilisant la fonction ouvrirUnFichier() définie plus haut

donnees_1 = ouvrirUnFichier("data/Loi-normale-Test-1.csv")
donnees_2 = ouvrirUnFichier("data/Loi-normale-Test-2.csv")

# Afficher les premières lignes pour vérifier le chargement
print("Aperçu du fichier 1 :")
print(donnees_1.head())

print("Aperçu du fichier 2 :")
print(donnees_2.head())


# Consigne 2 : réaliser le test de normalité sur chaque fichier

# On importe le test de Shapiro-Wilk
from scipy.stats import shapiro

# On teste si les valeurs de chaque fichier suivent une loi normale
test1 = scipy.stats.shapiro(donnees_1.iloc[:, 0])
test2 = scipy.stats.shapiro(donnees_2.iloc[:, 0])

print("Résultat du test 1 :", test1)
print("Résultat du test 2 :", test2)

# À cause de l'effet de taille, la p-value s'approche de 0 et maximiserait le risque alpha. Pour décider correctement, on arbitre donc sur la valeur de la statistique W.
# Le test de Shapiro renvoie deux valeurs (statistique, p-value), on extrait la statistique (indice 0) pour chaque test.
stat1 = test1[0]
stat2 = test2[0]

# On fixe un seuil critique pour la statistique W (proche de 1 = loi normale).
seuil_normalite = 0.90

# Test d'interprétation pour le Fichier 1
if stat1 > seuil_normalite:
    print(f"Fichier 1 : La valeur de la statistique W ({stat1:.4f}) est très proche de 1.")
    print("Le Fichier 1 suit une LOI NORMALE.")
    print("(La p-value est trompeuse ici à cause de l'effet de grand échantillon).")
else:
    print(f"Fichier 1 : La valeur de la statistique W ({stat1:.4f}) est éloignée de 1.")
    print("Le Fichier 1 ne suit PAS une loi normale.")

# Test d'interprétation pour le Fichier 2
if stat2 > seuil_normalite:
    print(f"Fichier 2 : La valeur de la statistique W ({stat2:.4f}) est très proche de 1.")
    print("Le Fichier 2 suit une LOI NORMALE.")
    print("(La p-value est trompeuse ici à cause de l'effet de grand échantillon).")
else:
    print(f"Fichier 2 : La valeur de la statistique W ({stat2:.4f}) est éloignée de 1.")
    print("Le Fichier 2 ne suit PAS une loi normale.")


# Question bonus
print("Question bonus")
print("Réponse disponible dans le rapport d'activité.")
