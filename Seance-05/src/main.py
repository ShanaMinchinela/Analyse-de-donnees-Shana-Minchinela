#coding:utf8

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import scipy.stats
import math

def ouvrirUnFichier(nom):
    with open(nom, "r", encoding='utf-8') as fichier:
        contenu = pd.read_csv(fichier)
    return contenu

def conversionLog(liste):
    log = []
    for element in liste:
        log.append(math.log(element))
    return log

def ordreDecroissant(liste):
    liste.sort(reverse = True)
    return liste

def ordrePopulation(pop, etat):
    ordrepop = []
    for element in range(0, len(pop)):
        if np.isnan(pop[element]) == False:
            ordrepop.append([float(pop[element]), etat[element]])
    ordrepop = ordreDecroissant(ordrepop)
    for element in range(0, len(ordrepop)):
        ordrepop[element] = [element + 1, ordrepop[element][1]]
    return ordrepop

def classementPays(ordre1, ordre2):
    classement = []
    if len(ordre1) <= len(ordre2):
        for element1 in range(0, len(ordre2) - 1):
            for element2 in range(0, len(ordre1) - 1):
                if ordre2[element1][1] == ordre1[element2][1]:
                    classement.append([ordre1[element2][0], ordre2[element1][0], ordre1[element2][1]])
    else:
        for element1 in range(0, len(ordre1) - 1):
            for element2 in range(0, len(ordre2) - 1):
                if ordre2[element2][1] == ordre1[element1][1]:
                    classement.append([ordre1[element1][0], ordre2[element2][0], ordre1[element1][1]])
    return classement

# Question 2
print("Question 2")

# Ouvrir le fichier en utilisant la fonction locale ouvrirUnFichier()
sipri = ouvrirUnFichier("data/SIPRI-1949-2025.csv")
print(sipri.head())

# Question 3
print("Question 3")

# "Code ISO" : code ISO du territoire
# "Country" : territory name
# "État" : nom du territoire
# "Continent" : Continent
# "1949","1950","1951","1952","1953","1954","1955","1956","1957","1958","1959","1960","1961","1962","1963","1964","1965","1966","1967","1968","1969","1970","1971","1972","1973","1974","1975","1976","1977","1978","1979","1980","1981","1982","1983","1984","1985","1986","1987","1988","1989","1990","1991","1992","1993","1994","1995","1996","1997","1998","1999","2000","2001","2002","2003","2004","2005","2006","2007","2008","2009","2010","2011","2012","2013","2014","2015","2016","2017","2018","2019","2020","2021","2022","2023","2024","2025" : 77 colonnes des différentes années

# On prend la colonne "2025" du tableau et on la transforme en liste
colonne2025 = sipri["2025"].tolist()

# On crée une liste vide qui va recevoir les valeurs valides
depenses = []

for valeur in colonne2025: # On passe en revue chaque valeur de la colonne, une par une
    if not np.isnan(valeur) and valeur != 0.0: # On garde la valeur seulement si elle n'est pas vide (NaN) ET différente de 0
        depenses.append(valeur) # On l'ajoute à la liste des dépenses valides

# On affiche le nombre d'États retenus pour vérifier
print(len(depenses), "États avec une dépense non nulle en 2025")


# Question 4

print("Question 4")
# On trie la liste "depenses" du plus grand au plus petit, et on range le résultat dans la même variable
depenses = ordreDecroissant(depenses)
# On affiche les 10 plus grosses dépenses pour vérifier
print(depenses[:10])


# Question 5
print("Question 5")

# On crée la liste des rangs : 1, 2, 3, ... jusqu'au nombre d'États
rangs = list(range(1, len(depenses) + 1))

# On prépare une nouvelle figure
plt.figure()

# On trace un point pour chaque État : rang en x, dépenses en y
plt.plot(rangs, depenses, "o")

# On ajoute les titres des axes et le titre du graphique
plt.xlabel("Rang")
plt.ylabel("Dépenses militaires 2025 (milliards USD)")
plt.title("Loi rang-taille des dépenses militaires (2025)")

# On enregistre l'image dans le dossier src
plt.savefig("data/rang_taille.png", dpi=150)

# On ferme la figure pour libérer la mémoire
plt.close()


# Question 6
print("Question 6")

# On convertit les rangs et les dépenses en logarithme
logRangs = conversionLog(rangs)
logDepenses = conversionLog(depenses)

# On prépare une nouvelle figure
plt.figure()

# On trace un point par État : log(rang) en x, log(dépenses) en y
plt.plot(logRangs, logDepenses, "o")

# Titres des axes et du graphique
plt.xlabel("log(rang)")
plt.ylabel("log(dépenses)")
plt.title("Loi rang-taille des dépenses militaires (axes logarithmiques)")

# On enregistre l'image dans le dossier src
plt.savefig("data/rang_taille_log.png", dpi=150)

# On ferme la figure
plt.close()


# Question 7
print("Question 7")
# Pour un seul classement, comme les dépenses militaires de 2025, on ne peut
# pas faire de test sur les rangs. Un rang est calculé directement à partir
# de la valeur : le plus gros budget a le rang 1, le suivant le rang 2, et
# ainsi de suite. Si on mesurait le lien entre le rang et la valeur, on
# trouverait toujours une relation parfaite, ce qui ne nous apprendrait rien.
# La loi rang-taille permet seulement de décrire la hiérarchie entre les États.
#
# En revanche, on peut faire un test quand on compare deux classements des
# mêmes États, par exemple deux années différentes. Les rangs forment une
# variable ordinale : on peut ordonner les États, mais on ne peut pas
# calculer de moyenne ni supposer une loi normale. On utilise donc des tests
# non paramétriques : le coefficient de corrélation des rangs de Spearman et
# la concordance des rangs de Kendall.


# Question 8
print("Question 8")


# Question 9
print("Question 9")
# On ouvre le fichier Le Monde et on le range dans la variable "monde"
monde = ouvrirUnFichier("data/Le-Monde-HS-Etats-du-monde-2007-2026.csv")
# On affiche les 5 premières lignes pour vérifier
print(monde.head())
# On affiche la liste des noms de colonnes utile pour la question 10
print(monde.columns.tolist())


# Question 10
print("Question 10")
# On isole chaque colonne et on la transforme en liste Python
etats = monde["État"].tolist()
# On convertit chaque colonne en nombres (les valeurs illisibles deviennent vides)
pop2007 = pd.to_numeric(monde["Pop 2007"], errors="coerce").tolist()
pop2026 = pd.to_numeric(monde["Pop 2026"], errors="coerce").tolist()
dens2007 = pd.to_numeric(monde["Densité 2007"], errors="coerce").tolist()
dens2026 = pd.to_numeric(monde["Densité 2026"], errors="coerce").tolist()

# Question 11
print("Question 11")
# On classe chaque liste dans l'ordre décroissant, en conservant le nom de l'État correspondant. Le résultat est une liste de listes : chaque élément est une liste de deux éléments : le rang et le nom de l'État.
classPop2007 = ordrePopulation(pop2007, etats)
classPop2026 = ordrePopulation(pop2026, etats)
classDens2007 = ordrePopulation(dens2007, etats)
classDens2026 = ordrePopulation(dens2026, etats)

# On affiche les 5 premiers éléments de chaque classement pour vérifier
# Petite fonction qui affiche un classement proprement
def afficherClassement(titre, classement, nombre=5):
    print("")                       # ligne vide pour aérer
    print("=== " + titre + " ===")  # titre du classement
    for ligne in classement[:nombre]:
        # ligne[0] = le rang, ligne[1] = le nom de l'État
        print(str(ligne[0]) + ". " + str(ligne[1]))

afficherClassement("Population 2007", classPop2007)
afficherClassement("Population 2026", classPop2026)
afficherClassement("Densité 2007", classDens2007)
afficherClassement("Densité 2026", classDens2026)


# Question 12
print("Question 12")

# On compare le classement 2007 et le classement 2026 pour la population => chaque ligne obtenue a le format : [rang en 2007, rang en 2026, État]
comparaisonPop = classementPays(classPop2007, classPop2026)
comparaisonPop.sort() # On trie la liste selon la première colonne (le classement de 2007)

# Même chose pour la densité
comparaisonDens = classementPays(classDens2007, classDens2026)
comparaisonDens.sort()

# On affiche les 10 premières lignes pour vérifier
print("=== Population : rang 2007 / rang 2026 / État ===")
for ligne in comparaisonPop[:10]:
    print(str(ligne[0]) + " / " + str(ligne[1]) + " / " + str(ligne[2]))

print("=== Densité : rang 2007 / rang 2026 / État ===")
for ligne in comparaisonDens[:10]:
    print(str(ligne[0]) + " / " + str(ligne[1]) + " / " + str(ligne[2]))


# Question 13
print("Question 13")

# Population : on crée deux listes vides
# On passe en revue chaque ligne de la comparaison avec chaque ligne = [rang 2007, rang 2026, État]
rangsPop2007 = []
rangsPop2026 = []
for ligne in comparaisonPop:
    rangsPop2007.append(ligne[0])   # 1re colonne : rang en 2007
    rangsPop2026.append(ligne[1])   # 2e colonne : rang en 2026

# Densité : même chose
rangsDens2007 = []
rangsDens2026 = []
for ligne in comparaisonDens:
    rangsDens2007.append(ligne[0])
    rangsDens2026.append(ligne[1])


# Question 14
print("Question 14")

# POPULATION (2007 vs 2026) : on calcule les coefficients de corrélation des rangs et la concordance des rangs

# Spearman : corrélation des rangs (la fonction renvoie 2 valeurs : le coefficient et la p-value)
rhoPop, pRhoPop = scipy.stats.spearmanr(rangsPop2007, rangsPop2026)
# Kendall : concordance des rangs
tauPop, pTauPop = scipy.stats.kendalltau(rangsPop2007, rangsPop2026)

print("POPULATION 2007 vs 2026")
print("Spearman : coefficient =", round(rhoPop, 3), "| p-value =", pRhoPop)
print("Kendall  : coefficient =", round(tauPop, 3), "| p-value =", pTauPop)


# DENSITÉ (2007 vs 2026) : on calcule les coefficients de corrélation des rangs et la concordance des rangs

# Spearman : corrélation des rangs
rhoDens, pRhoDens = scipy.stats.spearmanr(rangsDens2007, rangsDens2026)
# Kendall : concordance des rangs
tauDens, pTauDens = scipy.stats.kendalltau(rangsDens2007, rangsDens2026)

print("DENSITÉ 2007 vs 2026")
print("Spearman : coefficient =", round(rhoDens, 3), "| p-value =", pRhoDens)
print("Kendall  : coefficient =", round(tauDens, 3), "| p-value =", pTauDens)


# Questions Bonus
print("Questions Bonus")

# Question Bonus 1 : sur les dépenses militaires
print("Question Bonus 1 : sur les dépenses militaires")

# ALGORITHME
# 1. Pour chaque année de 1949 à 2025, classer les États du plus grand
#    budget militaire au plus petit.
# 2. Prendre la première année (1949) et la comparer avec 1950, puis
#    avec 1951, et ainsi de suite jusqu'à 2025.
# 3. Passer à l'année suivante (1950) et la comparer avec toutes les
#    années qui viennent après elle (1951, 1952, ...).
# 4. Continuer jusqu'à ce que toutes les paires d'années aient été
#    comparées (chaque paire une seule fois).
# 5. Pour chaque paire, mesurer à quel point les deux classements se ressemblent : coefficient de corrélation des rangs (Spearman) et concordance des rangs (Kendall).

# FONCTION LOCALE 1 : classer les États pour une année donnée. Elle prend le tableau et une année (ex. "2020"), et renvoie une liste de couples [rang, État], du plus gros budget au plus petit.
def classementAnnee(tableau, annee):
    valeurs = []
    for v in tableau[annee].tolist():
        # Un budget de 0 signifie "pas de donnée" : on le remplace par une
        # valeur vide pour que l'État ne soit pas classé cette année-là
        if v == 0.0:
            valeurs.append(np.nan)
        else:
            valeurs.append(v)
    return ordrePopulation(valeurs, tableau["État"].tolist())

# FONCTION LOCALE 2 : comparer deux classements. Elle prend deux classements et renvoie deux nombres entre -1 et 1 : le coefficient de Spearman et celui de Kendall.
# Plus les coefficients sont proches de 1, plus les deux classements se ressemblent.
def comparerClassements(ordre1, ordre2):
    # La fonction classementPays du prof ne marche que si le premier
    # classement est le plus court (ou de même longueur que le second).
    # Si ce n'est pas le cas, on échange les deux classements.
    # Le résultat reste identique : Spearman et Kendall donnent la même
    # valeur quel que soit l'ordre des deux listes.
    if len(ordre1) > len(ordre2):
        ordre1, ordre2 = ordre2, ordre1

    # Pour chaque État présent dans les deux classements, on note son rang dans le premier et dans le second : [rang 1, rang 2, État].
    # Les États qui ne figurent que dans un des deux classements sont ignorés.
    comparaison = classementPays(ordre1, ordre2)
    comparaison.sort()

    # On sépare les rangs du premier classement et ceux du second dans deux listes. Un même État occupe la même position dans les deux.
    rangs1 = []
    rangs2 = []
    for ligne in comparaison:
        rangs1.append(ligne[0])
        rangs2.append(ligne[1])

    # Avec moins de 3 États en commun, les coefficients n'ont pas de sens
    if len(rangs1) < 3:
        return None, None

    # Spearman : corrélation entre les deux listes de rangs
    rho, p1 = scipy.stats.spearmanr(rangs1, rangs2)
    # Kendall : proportion de paires d'États classées dans le même ordre
    tau, p2 = scipy.stats.kendalltau(rangs1, rangs2)
    return rho, tau

# Étape 1 de l'algorithme : un classement par année
anneeDebut = 1949
anneeFin = 2025

annees = []
for a in range(anneeDebut, anneeFin + 1):
    annees.append(str(a))

classements = [] # classements[0] = première année, classements[1] = suivante, etc.
for annee in annees:
    classements.append(classementAnnee(sipri, annee))

# Étapes 2 à 5 de l'algorithme : toutes les comparaisons deux à deux, une seule fois par paire d'années. On range les résultats dans une liste de listes : chaque élément est [année 1, année 2, coefficient Spearman, coefficient Kendall].
resultats = []
for i in range(len(annees)):
    # j commence juste après i : chaque paire n'est faite qu'une seule fois
    for j in range(i + 1, len(annees)):
        rho, tau = comparerClassements(classements[i], classements[j])
        resultats.append([annees[i], annees[j], rho, tau])

# Vérification : le nombre de comparaisons et les 5 premières
print(len(resultats), "comparaisons effectuées")
for ligne in resultats[:5]:
    print(ligne[0], "avec", ligne[1], ": Spearman =", ligne[2], "| Kendall =", ligne[3])



# Question Bonus 2 : sur la population mondiale
print("Question Bonus 2 : sur la population mondiale")

# ÉTAPE 1 : fonction locale qui factorise l'analyse de deux classements. Elle prend deux listes de populations (ex. celles de 2007 et de 2026)et la liste des États, puis renvoie le coefficient de corrélation des rangs (Spearman) et la concordance des rangs (Kendall).
print("1. Fonction pour l'analyse de deux classements")

def analyseClassements(valeurs1, valeurs2, etats):
    # On classe les États du plus peuplé au moins peuplé pour chaque liste
    classement1 = ordrePopulation(valeurs1, etats)
    classement2 = ordrePopulation(valeurs2, etats)

    if len(classement1) > len(classement2):
        classement1, classement2 = classement2, classement1

    # Pour chaque État présent dans les deux classements, on note son rang dans le premier et dans le second : [rang 1, rang 2, État]
    comparaison = classementPays(classement1, classement2)
    comparaison.sort()

    # On sépare les rangs des deux classements dans deux listes
    rangs1 = []
    rangs2 = []
    for ligne in comparaison:
        rangs1.append(ligne[0])
        rangs2.append(ligne[1])

    # Spearman : corrélation entre les deux listes de rangs
    rho, p1 = scipy.stats.spearmanr(rangs1, rangs2)
    # Kendall : proportion de paires d'États classées dans le même ordre
    tau, p2 = scipy.stats.kendalltau(rangs1, rangs2)
    return rho, tau

# Test
rho, tau = analyseClassements(pop2007, pop2026, etats)
print("Test 2007 / 2026 : Spearman =", round(rho, 3), "| Kendall =", round(tau, 3))


# ÉTAPE 2 : concordance des rangs de l'ensemble des classements annuels de 2007 à 2026
print("2. Concordance des rangs de l'ensemble des classements annuels de 2007 à 2026")

# ALGORITHME
# 1. Faire la liste des années de 2007 à 2026 et récupérer, pour chaque année, la population de chaque État.
# 2. Prendre la première année (2007) et la comparer avec 2008, puis avec 2009, et ainsi de suite jusqu'à 2026.
# 3. Passer à l'année suivante (2008) et la comparer avec toutes les années qui viennent après elle jusqu'à 2026.
# 4. Continuer jusqu'à ce que toutes les paires d'années aient été comparées (chaque paire une seule fois).
# 5. Pour chaque paire, calculer la concordance des rangs (Kendall) avec la fonction analyseClassements.

# Point1 de l'algorithme : les années et leurs populations

anneesPop = [] # anneesPop contient les années trouvées, par exemple ["2007", "2008", ...]
populations = [] # populations contient une liste de populations par année, dans le même ordre

for a in range(2007, 2027):
    # On garde l'année seulement si la colonne "Pop ..." existe dans le fichier
    if "Pop " + str(a) in monde.columns:
        anneesPop.append(str(a))
        # On convertit la colonne en nombres (le texte devient une valeur vide)
        populations.append(pd.to_numeric(monde["Pop " + str(a)], errors="coerce").tolist())
print("Années trouvées :", anneesPop)

# Points 2 à 5 de l'algorithme : toutes les comparaisons deux à deux

concordances = []
for i in range(len(anneesPop)):
    # i choisit la première année. j choisit la deuxième, toujours après i
    # (range(i + 1, ...)), pour que chaque paire ne soit faite qu'une seule fois.
    for j in range(i + 1, len(anneesPop)):
        # La fonction renvoie (Spearman, Kendall) : le [1] garde seulement Kendall, la concordance des rangs
        tau = analyseClassements(populations[i], populations[j], etats)[1]
        concordances.append([anneesPop[i], anneesPop[j], tau])

# Vérification : le nombre de comparaisons et les 5 premières
print(len(concordances), "comparaisons effectuées")
for ligne in concordances[:5]:
    print(ligne[0], "avec", ligne[1], ": Kendall =", ligne[2])
