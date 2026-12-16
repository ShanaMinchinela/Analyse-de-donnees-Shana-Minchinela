#coding:utf8

import os   
import numpy as np  # calcul numérique (tableaux, racines carrées, sommes...)
import pandas as pd   # tableaux de données (DataFrame)
from sklearn.preprocessing import StandardScaler    # pour centrer-réduire les données
from sklearn.decomposition import PCA   # l'A.C.P. de Scikit-learn
import pandas as pd     # l'A.C.M. (objet MCA)
import scipy
import scipy.stats
import prince
import matplotlib
matplotlib.use("Agg")  # les graphiques sont enregistrés dans img/ (utile dans Docker)
import matplotlib.pyplot as plt  # graphiques
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster # indispensables pour la question bonus (C.A.H.)

# Chemins : les données sont dans data/, les images seront enregistrées dans img/
DOSSIER = os.path.dirname(os.path.abspath(__file__))
DOSSIER_DONNEES = os.path.join(DOSSIER, "data")
DOSSIER_IMG = os.path.join(DOSSIER, "img")
os.makedirs(DOSSIER_IMG, exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 12)
pd.set_option("display.float_format", lambda x: f"{x:.3f}")

# Chemins : les données sont dans data/, les images seront enregistrées dans img/
def ouvrirUnFichier(nom):
    with open(nom, "r", encoding="utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu

# Question 1
print("Question 1 : Analyse en composantes principales")
# Analyse en composantes principales

# Question 1a
print("Question 1a")
# Je lis le fichier CSV avec la fonction définie plus haut
donnees = ouvrirUnFichier(os.path.join(DOSSIER_DONNEES, "SIPRI-1949-2025.csv"))
print(donnees.shape)    # (173, 81) : 173 États et 81 colonnes (4 d'identification + 77 années)

# Question 1b
print("Question 1b")

# "Code ISO" : code ISO du territoire
# "Country" : territory name
# "État" : nom du territoire
# "Continent" : Continent
# "1949","1950","1951","1952","1953","1954","1955","1956","1957","1958","1959","1960","1961","1962","1963","1964","1965","1966","1967","1968","1969","1970","1971","1972","1973","1974","1975","1976","1977","1978","1979","1980","1981","1982","1983","1984","1985","1986","1987","1988","1989","1990","1991","1992","1993","1994","1995","1996","1997","1998","1999","2000","2001","2002","2003","2004","2005","2006","2007","2008","2009","2010","2011","2012","2013","2014","2015","2016","2017","2018","2019","2020","2021","2022","2023","2024","2025" : 77 colonnes des différentes années

# Les individus (les lignes de l'analyse) sont identifiés par le "Code ISO"
individus = donnees["Code ISO"]
# Je garde aussi le nom de l'État et le continent : ils serviront à étiqueter les graphiques
etats = donnees["État"]
continents = donnees["Continent"]
# drop(columns = [...]) supprime une colonne : je répète l'opération pour les 4 colonnes non numériques
numeriques = donnees.drop(columns = ["Code ISO"])
numeriques = numeriques.drop(columns = ["Country"])
numeriques = numeriques.drop(columns = ["État"])
numeriques = numeriques.drop(columns = ["Continent"])
print(numeriques.shape)  # (173, 77) : il ne reste que les 77 années, ce sont les variables de l'A.C.P.

# Question 1c
print("Question 1c")
# Centrer-réduire = retrancher la moyenne de chaque colonne puis diviser par son écart type.
# Ainsi toutes les années ont la même échelle (moyenne 0, écart type 1) : A.C.P. normée.
scaler = StandardScaler()
X = scaler.fit_transform(numeriques)
# Remplacement des NaN par 0 (obligatoire, sinon l'A.C.P. renvoie une erreur).
# Après centrage, 0 correspond à la moyenne de la colonne : le NaN est traité comme une valeur moyenne.
X = np.nan_to_num(X, nan = 0.0)
n, p = X.shape   # n = nombre d'individus (173), p = nombre de variables (77)
print(n, "individus,", p, "variables")


# Question 1d
print("Question 1d")
# Je crée l'objet PCA avec autant de facteurs que de variables (77) puis je calcule avec fit()
acp = PCA(n_components = p)
acp.fit(X)
# Pour nommer les 77 colonnes des facteurs, je crée une liste avec une boucle : F1, F2, ..., F77
noms_facteurs = []
for i in range(p):
    noms_facteurs.append("F" + str(i + 1))
# Affichage de l'A.C.P.
print(acp)
# Constat : la console n'affiche que l'objet et ses paramètres (PCA(n_components=77)), pas les résultats.
# Les résultats sont rangés dans les attributs de l'objet (explained_variance_, components_...),
# il faut donc aller les chercher un par un.

# Question 1e
print("Question 1e")
# print(pca.explained_variance_)
# Variance portée par chaque facteur (calculée par Scikit-learn avec n-1 au dénominateur)
print(acp.explained_variance_)
# Variance expliquée en pourcentage
print(acp.explained_variance_ratio_ * 100)
# Calcul des valeurs propres
# Le cours divise par n et non n-1 : je corrige donc par le facteur (n-1)/n
valeurs_propres = (n - 1) / n * acp.explained_variance_
print(valeurs_propres)
# La somme des valeurs propres est l'inertie totale. Elle vaut 48,7 et non 77 car les NaN remplacés
# par 0 diminuent la variance de chaque colonne.
print("Somme des valeurs propres (inertie totale) :", valeurs_propres.sum())
print("Variance du premier facteur :", round(acp.explained_variance_ratio_[0] * 100, 1), "%")
# Constat : le premier facteur résume à lui seul 97,6 % de la variance.


# Question 1f
print("Question 1f")
# Coordonnées des individus
# Tableau récapitulatif de l'A.C.P. avec la méthode DataFrame de Pandas
resultat_acp = pd.DataFrame({
    "Facteur": noms_facteurs,
    "Valeur propre": valeurs_propres,
    "% variance expliquée": acp.explained_variance_ratio_ * 100,
    "% cumulé": np.cumsum(acp.explained_variance_ratio_) * 100   # variance cumulée
})
print(resultat_acp.head(10))   # je n'affiche que les 10 premiers facteurs pour la lisibilité


# Question 1g
print("Question 1g")

# transform() projette chaque État sur les facteurs : on obtient ses coordonnées
coord = acp.transform(X)
coord_individus = pd.DataFrame(coord, index = individus, columns = noms_facteurs)
print(coord_individus.iloc[:, :5].head(10))   # 5 premiers facteurs, 10 premiers États

# Visualisation des individus
# Mapping : chaque point est un État, placé selon ses coordonnées sur F1 (x) et F2 (y)
couleurs = {"Afrique": "tab:orange", "Amérique": "tab:green", "Asie": "tab:red",
            "Europe": "tab:blue", "Océanie": "tab:purple"}
fig, ax = plt.subplots(figsize = (12, 9))
for continent, couleur in couleurs.items():
    masque = (continents == continent).values   # sélectionne les États du continent
    ax.scatter(coord[masque, 0], coord[masque, 1], s = 25, color = couleur, label = continent)
for i in range(n):
    ax.annotate(individus[i], (coord[i, 0], coord[i, 1]), fontsize = 6, alpha = 0.8)   # code ISO à côté du point
ax.axhline(0, color = "grey", linewidth = 0.5)   # axes passant par l'origine
ax.axvline(0, color = "grey", linewidth = 0.5)
ax.set_xlabel("F1 (" + str(round(acp.explained_variance_ratio_[0] * 100, 1)) + " %)")
ax.set_ylabel("F2 (" + str(round(acp.explained_variance_ratio_[1] * 100, 1)) + " %)")
ax.set_title("A.C.P. - mapping des individus (dépenses militaires 1949-2025)")
ax.legend()
fig.savefig(os.path.join(DOSSIER_IMG, "acp_individus.png"), dpi = 150, bbox_inches = "tight")   # image dans img/
plt.close(fig)


# Contribution des individus
# Question 1h
print("Question 1h")

# Contribution d'un individu à un facteur = (sa coordonnée au carré) / (n x valeur propre du facteur).
# Elle dit quelle part de l'axe est construite par cet individu (la somme sur les individus fait 100 %).
contributions = coord ** 2
for k in range(p):
    contributions[:, k] = contributions[:, k] / (n * valeurs_propres[k])

# Noms des 77 colonnes de contributions : CTR_F1, CTR_F2, ... (liste créée avec une boucle)
noms_contributions = []
for k in range(p):
    noms_contributions.append("CTR_F" + str(k + 1))
contributions_individus = pd.DataFrame(contributions, index = individus, columns = noms_contributions)
print((contributions_individus.iloc[:, :5].head(10)) * 100)   # en pourcentage
print("Les 10 individus qui contribuent le plus à F1 (en %) :")
print((contributions_individus["CTR_F1"] * 100).sort_values(ascending = False).head(10))
print("Les 10 individus qui contribuent le plus à F2 (en %) :")
print((contributions_individus["CTR_F2"] * 100).sort_values(ascending = False).head(10))

# Qualité de représentation (cosinus carré) des individus
# cos² = (coordonnée au carré) / (distance au carré de l'individu à l'origine)
# Il mesure à quel point l'individu est bien représenté sur un facteur (proche de 1 = très bien)
distances_origine = np.sum(X ** 2, axis = 1)
cos2 = coord ** 2
for k in range(p):
    # np.divide avec where : les individus sans aucune donnée (distance nulle) gardent 0 au lieu d'une erreur
    cos2[:, k] = np.divide(cos2[:, k], distances_origine,
                           out = np.zeros(n), where = distances_origine > 0)

# Noms des 77 colonnes de cos² : COS2_F1, COS2_F2, ... (liste créée avec une boucle)
noms_cos2 = []
for k in range(p):
    noms_cos2.append("COS2_F" + str(k + 1))
qualite_individus = pd.DataFrame(cos2, index = individus, columns = noms_cos2)
print(qualite_individus.iloc[:, :5].head(10))
# Qualité sur le plan F1-F2 = somme des cos² des deux axes
cos2_plan = qualite_individus["COS2_F1"] + qualite_individus["COS2_F2"]
print("Qualité de représentation sur le plan F1-F2 :")
print("  moyenne :", round(cos2_plan.mean(), 3))
print("  individus avec cos² (F1+F2) > 0.8 :", int((cos2_plan > 0.8).sum()), "sur", n)
print("  individus avec cos² (F1+F2) < 0.5 :", int((cos2_plan < 0.5).sum()), "sur", n)
print("  individus sans aucune donnée (cos² = 0) :", list(individus[distances_origine == 0]))


# Coordonnées des variables : cercle de corrélation
# Question 1i
print("Question 1i")
# Les coordonnées d'une variable sur un facteur = corrélation entre la variable et le facteur.
# Elles s'obtiennent en multipliant les vecteurs propres (components_) par la racine de la valeur propre.

# Racine carrée des valeurs propres
racine_valeurs_propres = np.sqrt(valeurs_propres)

# Matrice vide pour avoir les coordonnées (77 variables x 77 facteurs), remplie ensuite avec une boucle
coord_variables = np.zeros((p, p))
for k in range(p):
    coord_variables[:, k] = acp.components_[k, :] * racine_valeurs_propres[k]

# Création d'un DataFrame : les lignes sont les années, les colonnes les facteurs
coord_variables = pd.DataFrame(coord_variables, index = numeriques.columns, columns = noms_facteurs)
print(coord_variables.iloc[:, :5].head(10))

# Visualisation du cercle de corrélation
# Chaque année est une flèche. Plus elle est proche du cercle, mieux la variable est représentée.
fig, ax = plt.subplots(figsize = (9, 9))
ax.set_xlim(-1.05, 1.05)
ax.set_ylim(-1.05, 1.05)
ax.add_patch(plt.Circle((0, 0), 1, color = "black", fill = False))   # le cercle de rayon 1
ax.axhline(0, color = "grey", linewidth = 0.5)
ax.axvline(0, color = "grey", linewidth = 0.5)
for j in range(p):
    x, y = coord_variables.iloc[j, 0], coord_variables.iloc[j, 1]
    ax.arrow(0, 0, x, y, color = "tab:blue", alpha = 0.5, head_width = 0.01, length_includes_head = True)
    if j % 4 == 0 or j == p - 1:   # une année sur quatre est étiquetée pour garder un graphique lisible
        ax.annotate(coord_variables.index[j], (x, y), fontsize = 7)
ax.set_xlabel("F1 (" + str(round(acp.explained_variance_ratio_[0] * 100, 1)) + " %)")
ax.set_ylabel("F2 (" + str(round(acp.explained_variance_ratio_[1] * 100, 1)) + " %)")
ax.set_title("A.C.P. - cercle de corrélation (années)")
ax.set_aspect("equal")
fig.savefig(os.path.join(DOSSIER_IMG, "acp_cercle_correlation.png"), dpi = 150, bbox_inches = "tight")
plt.close(fig)
# Commentaire dans le rapport en pdf


# Question 2
print("Question 2 : Analyse factorielle de correspondances multiples")
# Analyse factorielle de correspondances multiples

# Question 2a
print("Question 2a")
# Je récupère le fichier des chiens
chiens = ouvrirUnFichier(os.path.join(DOSSIER_DONNEES, "chiens.csv"))
print(chiens.head())

# Question 2b
print("Question 2b")
# Les individus (lignes) sont les races ; les variables sont les 8 caractéristiques qualitatives
races = chiens["Race"]
# J'isole dans un tableau Pandas les 8 colonnes qualitatives : ce sont les variables de l'A.C.M.
# Les doubles crochets [[ ]] permettent de sélectionner plusieurs colonnes à la fois
variables = chiens[["Taille", "Poids", "Vitesse", "Intelligence", "Affection", "Agressivité", "Fonction", "Origine"]]
print(races.shape)       # (27,) : 27 races
print(variables.shape)   # (27, 8) : 27 races décrites par 8 variables
print(variables.head())  # aperçu : les modalités sont des catégories (TA++, PO-, Chasse, France...)

# Question 2c
print("Question 2c")
# Calcul du tableau disjonctif complet (T.D.C.) : get_dummies() crée une colonne par modalité,
# avec 1 si la race a cette modalité et 0 sinon (dtype = int pour avoir des 0/1 et non des True/False)
tdc = pd.get_dummies(variables, dtype = int)
tdc.index = races   # les lignes du tableau portent le nom des races
print(tdc.shape)  # 27 races x 28 modalités
print(tdc.head())

# Question 2d
print("Question 2d")
# L'A.C.M. de Prince s'appelle MCA. n_components = 8 : on demande 8 facteurs.
acm = prince.MCA(n_components = 8, random_state = 42)
acm = acm.fit(tdc)   # calcul de l'A.C.M.
print(acm)


# Question 2e
print("Question 2e")

# Calcul des valeurs propres : une par facteur
valeurs_propres_acm = np.array(acm.eigenvalues_)

# Inertie totale de l'A.C.M. = (nombre de modalités - nombre de variables) / nombre de variables
inertie_totale = (tdc.shape[1] - variables.shape[1]) / variables.shape[1]   # (28 - 8) / 8 = 2,5

# Noms des 8 facteurs (liste créée avec une boucle)
noms_facteurs_acm = []
for k in range(8):
    noms_facteurs_acm.append("F" + str(k + 1))

# Pourcentage d'inertie de chaque facteur et cumul
pourcentages = valeurs_propres_acm / inertie_totale * 100
tableau_vp = pd.DataFrame({
    "Facteur": noms_facteurs_acm,
    "Valeur propre": valeurs_propres_acm,
    "% inertie": pourcentages,
    "% cumulé": np.cumsum(pourcentages)
})
print(tableau_vp)
# Constat : F1 porte 19,7 % et F2 15,1 % : l'information est répartie sur plusieurs facteurs.


# Question 2f
print("Question 2f")
# Coordonnées des lignes (les races) et des colonnes (les modalités) sur les 8 facteurs
coord_lignes = acm.row_coordinates(tdc)
coord_colonnes = acm.column_coordinates(tdc)
# Je renomme les colonnes F1, F2, ... pour que ce soit plus clair
coord_lignes.columns = noms_facteurs_acm
coord_colonnes.columns = noms_facteurs_acm
print(coord_lignes)
print(coord_colonnes)


# Question 2g
print("Question 2g")
# Visualiser les deux premiers facteurs
# Mapping simultané : races (points bleus) et modalités (triangles rouges) sur la même carte
fig, ax = plt.subplots(figsize = (12, 9))
ax.scatter(coord_lignes["F1"], coord_lignes["F2"], color = "tab:blue", s = 25, label = "Races (lignes)")
for nom in coord_lignes.index:
    ax.annotate(nom, (coord_lignes.loc[nom, "F1"], coord_lignes.loc[nom, "F2"]), color = "tab:blue", fontsize = 8)
ax.scatter(coord_colonnes["F1"], coord_colonnes["F2"], color = "tab:red", marker = "^", s = 40, label = "Modalités (colonnes)")
for nom in coord_colonnes.index:
    ax.annotate(nom, (coord_colonnes.loc[nom, "F1"], coord_colonnes.loc[nom, "F2"]), color = "tab:red", fontsize = 8)
ax.axhline(0, color = "grey", linewidth = 0.5)
ax.axvline(0, color = "grey", linewidth = 0.5)
ax.set_xlabel("Facteur 1 (" + str(round(pourcentages[0], 1)) + " %)")
ax.set_ylabel("Facteur 2 (" + str(round(pourcentages[1], 1)) + " %)")
ax.set_title("A.C.M. - mapping des races de chiens et des modalités")
ax.legend()
fig.savefig(os.path.join(DOSSIER_IMG, "acm_mapping.png"), dpi = 150, bbox_inches = "tight")
plt.close(fig)
# Lecture : le facteur 1 oppose les petits chiens de compagnie, légers et affectueux (à droite)
# aux grands chiens lourds d'utilité (à gauche)


# Question 2h
print("Question 2h")

# Calculer la contribution de l'A.C.M. avec `Prince` des lignes
# Prince ne fournit pas cette fonction pour l'A.C.M. : je la calcule à partir de ses résultats.
# Contribution d'un point à un facteur = (poids du point x sa coordonnée au carré) / valeur propre du facteur.
# Elle dit quelle part du facteur est construite par ce point (la somme fait 100 % pour chaque facteur).
Z = tdc.values.astype(float)               # le T.D.C. sous forme de matrice de 0 et de 1
P = Z / Z.sum()                            # fréquences (le total du tableau vaut 1)
poids_lignes = P.sum(axis = 1)             # poids de chaque race (ici 1/27 pour toutes)
poids_colonnes = P.sum(axis = 0)           # poids de chaque modalité (proportionnel à son effectif)
valeurs_propres_acm = np.array(acm.eigenvalues_)   # valeurs propres des 8 facteurs
contributions_lignes = coord_lignes.pow(2).mul(poids_lignes, axis = 0).div(valeurs_propres_acm, axis = 1)
contributions_lignes.columns = ["CTR_F" + str(k + 1) for k in range(8)]
print(contributions_lignes * 100)          # en pourcentage


# Calculer la contribution de l'A.C.M. avec `Prince` des colonnes
contributions_colonnes = coord_colonnes.pow(2).mul(poids_colonnes, axis = 0).div(valeurs_propres_acm, axis = 1)
contributions_colonnes.columns = ["CTR_F" + str(k + 1) for k in range(8)]
print(contributions_colonnes * 100)        # en pourcentage


# Question bonus
print("Question bonus")

# La C.A.H. (classification ascendante hiérarchique) regroupe les États qui se ressemblent.
# Principe : au départ, chaque État est une classe à lui seul ; à chaque étape on fusionne
# les deux classes les plus proches, jusqu'à n'avoir plus qu'une seule classe.

# 1. Données : je pars des résultats de l'A.C.P., c'est-à-dire des coordonnées des États sur les facteurs.
# Je garde les 2 premiers facteurs (F1 et F2), qui résument 99 % de l'information.
k_axes = 2
coord_cah = coord[:, :k_axes]

# 2. Construction de l'arbre : linkage() fait toutes les fusions successives.
# method = "ward" : on fusionne les deux classes dont le regroupement fait perdre le moins d'inertie
# (c'est le critère le plus utilisé, il donne des classes compactes).
# metric = "euclidean" : la distance entre deux États est la distance euclidienne sur le plan F1-F2.
liaison = linkage(coord_cah, method = "ward", metric = "euclidean")

# 3. Choix du nombre de classes : je regarde la hauteur des derniers regroupements.
# Un grand saut entre deux hauteurs veut dire qu'on fusionne des classes très différentes :
# il vaut mieux couper l'arbre juste avant.
print("Hauteurs des 8 derniers regroupements :", np.round(liaison[-8:, 2], 2))
# Le plus grand saut (de 21 à 126) isole seulement les États-Unis, ce qui donnerait 2 classes.
# Je coupe donc plus bas, à 4 classes, pour avoir une typologie plus riche.
nb_classes = 4
# fcluster() coupe l'arbre et donne à chaque État le numéro de sa classe (de 1 à 4)
classes = fcluster(liaison, t = nb_classes, criterion = "maxclust")

# 4. Dendrogramme : l'arbre complet des fusions (les États sont en bas, la hauteur = distance de fusion)
fig, ax = plt.subplots(figsize = (18, 7))
# seuil = hauteur de coupe, placée entre le regroupement qui laisse 4 classes et celui qui en laisse 3
seuil = (liaison[n - nb_classes, 2] + liaison[n - nb_classes - 1, 2]) / 2
dendrogram(liaison, labels = individus.values, color_threshold = seuil, leaf_rotation = 90, leaf_font_size = 6, ax = ax)
ax.axhline(seuil, color = "black", linestyle = "--", linewidth = 0.8)   # ligne pointillée = coupe de l'arbre
ax.set_title("C.A.H. (Ward) sur les deux premiers facteurs de l'A.C.P. - dendrogramme")
ax.set_ylabel("Distance de Ward")
fig.savefig(os.path.join(DOSSIER_IMG, "cah_dendrogramme.png"), dpi = 150, bbox_inches = "tight")
plt.close(fig)

# 5. Les classes sur le plan factoriel : je reprends le mapping de l'A.C.P.
# mais chaque État est colorié selon sa classe de la C.A.H.
fig, ax = plt.subplots(figsize = (12, 9))
palette = plt.get_cmap("tab10")
for c in range(1, nb_classes + 1):
    masque = classes == c   # les États de la classe c
    ax.scatter(coord[masque, 0], coord[masque, 1], s = 30, color = palette(c - 1),
               label = "Classe " + str(c) + " (" + str(masque.sum()) + ")")
for i in range(n):
    ax.annotate(individus[i], (coord[i, 0], coord[i, 1]), fontsize = 6, alpha = 0.8)
ax.axhline(0, color = "grey", linewidth = 0.5)
ax.axvline(0, color = "grey", linewidth = 0.5)
ax.set_xlabel("F1 (" + str(round(acp.explained_variance_ratio_[0] * 100, 1)) + " %)")
ax.set_ylabel("F2 (" + str(round(acp.explained_variance_ratio_[1] * 100, 1)) + " %)")
ax.set_title("C.A.H. - classes sur le plan factoriel de l'A.C.P.")
ax.legend()
fig.savefig(os.path.join(DOSSIER_IMG, "cah_classes.png"), dpi = 150, bbox_inches = "tight")
plt.close(fig)

# 6. Composition des classes (j'affiche les noms seulement pour les petites classes)
for c in range(1, nb_classes + 1):
    membres = list(individus[classes == c])
    print("Classe", c, ":", len(membres), "états")
    if len(membres) <= 12:
        print("  ", ", ".join(membres))

# Commentaire disponible dans le rapport en pdf