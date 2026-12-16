#coding:utf8

import os
import pandas as pd
import requests

#Consulter : https://rtavenar.github.io/poly_python/content/api.html
#Autres A.P.I. : https://www.data.gouv.fr/dataservices/search

def geturl(method, format, stations, start, end, token):
    stationstexte = ""
    for element in stations:
        stationstexte = stationstexte + "&stations[]={}".format(element)
    return "https://www.infoclimat.fr/opendata/?version=2&method={}&format={}{}&start={}&end={}&token={}".format(method, format, stationstexte, start, end, token)

def testConnexion(reponse):
    if str(reponse) == "<Response [200]>":
        data = str(reponse.text)
        data = data.split("\n")#La fonction crée une liste des lignes à partir des sauts de ligne.
        data2 = []
        for element in data:
            data2.append(element.split(";"))#La fonction crée les colonnes lorsqu'elles existent pour chacune des lignes identifiées.
        return data2
    else:
        return "Erreur de connexion : {}".format(str(reponse))

# Manipulations
print("Manipulations")

# Remplir les variables qui étaient vides
method = "get"#méthode de l'A.P.I. Rest
format = "csv"#format des données
stations = ["000BV"]#codes des données
start = "2026-10-01"#format : année-mois-jour
end = "2026-10-30"#format : année-mois-jour
token = "X1J0rX3mE79wupM3K09Z9eDp3hDFoCTXJgwPwBq2FkOs5OGNAYqBQ"#votre token


#    2. Téléchargement automatiquement des données.
print("2. Téléchargement automatiquement des données.")

# Tiret 1 : geturl() pour assembler l'adresse U.R.L.
print("Tiret 1 : url = geturl(...)")
# La fonction fournie geturl() assemble tous ces éléments dans une adresse U.R.L.
url = geturl(method, format, stations, start, end, token)
# On affiche l'adresse pour vérifier qu'elle ressemble bien à celle générée sur le site
print(url)

#    Tiret 2 : requests.get(url) et testConnexion()
print("Tiret 2")
# requests.get() envoie la requête à l'A.P.I. et renvoie la réponse du serveur
reponse = requests.get(url)
# On force l'encodage en utf-8 pour que les accents et le symbole ° s'affichent correctement
reponse.encoding = "utf-8"
# testConnexion() vérifie que la réponse est "200" (tout s'est bien passé),
# puis découpe le texte en lignes et en colonnes (séparées par des points-virgules)
data = testConnexion(reponse)
# En cas d'erreur, testConnexion() renvoie un texte (et non une liste) : on arrête alors le programme en l'affichant
if isinstance(data, str):
    raise SystemExit(data)
# Contrôle : nombre de lignes téléchargées et aperçu des premières lignes
print(len(data))
print(data[:8])

#    Tiret 3 : la boucle qui sépare data2, titre et metadata
print("Tiret 3")
# Les données téléchargées mélangent trois choses : des métadonnées, la ligne des titres de colonnes et les mesures
# On crée trois listes vides pour les séparer
data2 = []      # les mesures
titre = []      # les titres des colonnes
metadata = []   # les métadonnées
# On parcourt toutes les lignes avec leur numéro
for i in range(len(data)):
    ligne = data[i]
    # Les lignes 0, 1, 2, 3, 4 et 6 sont des métadonnées
    if i in [0, 1, 2, 3, 4, 6]:
        metadata.append(ligne)
    # La ligne 5 contient les titres des colonnes
    elif i == 5:
        titre = ligne
    # Le reste du tableau contient les mesures
    # On ignore les lignes vides (par exemple la dernière), qui n'ont qu'un seul élément
    elif len(ligne) > 1:
        data2.append(ligne)
# Contrôle : le nombre de titres doit être égal au nombre de colonnes de chaque ligne de mesures
print(len(titre), len(data2[0]))
print(titre)


#   3. Convertir les listes data2 et metadata en objet Pandas
print("3. Convertir les listes data2 et metadata en objet Pandas")
# On crée le dossier de sortie
os.makedirs("data", exist_ok = True)
# On transforme la liste des mesures en tableau Pandas, en réaffectant la variable data
data = pd.DataFrame(data2)
# On ajoute les titres des colonnes avec l'attribut columns
data.columns = titre
# data.shape donne (nombre de lignes, nombre de colonnes) : le deuxième nombre est le nombre de champs
print(data.shape)
# On affiche aussi les noms des colonnes pour les comparer à la liste du PDF
print(data.columns.tolist())
print(data.head())
# On transforme les métadonnées en tableau Pandas
metadata = pd.DataFrame(metadata)
print(metadata)
# On enregistre les mesures au format Excel avec to_excel() (index = False évite d'ajouter une colonne de numéros)
data.to_excel("data/infoclimat.xlsx", index = False)
# On enregistre les métadonnées au format C.S.V. avec to_csv(), en précisant l'encodage utf-8
metadata.to_csv("data/metadata.csv", encoding = "utf-8", index = False)

# Conclusion
print("Conclusion")
print ("J'ai téléchargé automatiquement les données météo de la station LATMOS-PARIS (octobre 2026) via l'A.P.I. d'Infoclimat, puis je les ai triées et enregistrées avec Pandas.")


#Bonus
print("Bonus")

# Tiret 1
print("Bonus - Tiret 1")
# On change uniquement le format : tout le reste (station, dates, token) est identique
format = "json"
# geturl() reconstruit l'adresse avec le nouveau format
urlJson = geturl(method, format, stations, start, end, token)
print(urlJson)

#Tiret 2
print("Bonus - Tiret 2")
# On envoie la requête à l'A.P.I.
reponseJson = requests.get(urlJson)
reponseJson.encoding = "utf-8"
# testConnexion() n'est pas adaptée au J.S.O.N. : on vérifie directement le code de réponse (200 = succès)
if reponseJson.status_code != 200:
    raise SystemExit("Erreur de connexion : {}".format(reponseJson))
# .json() transforme le texte reçu en objet Python (un dictionnaire de clés et de valeurs)
donnees = reponseJson.json()
print(type(donnees))
# On affiche les clés du premier niveau pour comprendre la structure de la réponse
print(donnees.keys())

#Tiret 3
print("Bonus - Tiret 3")
# Les mesures sont sous la clé "hourly", toutes les autres clés sont des métadonnées
mesures = donnees["hourly"]
metadataJson = {cle: valeur for cle, valeur in donnees.items() if cle != "hourly"}
print(type(mesures))
# Si "hourly" est un dictionnaire (une entrée par station), on récupère la liste de mesures de la station
if isinstance(mesures, dict):
    listes = [valeur for valeur in mesures.values() if isinstance(valeur, list)]
    mesures = listes[0]
# mesures est maintenant une liste de dictionnaires : une mesure par ligne, avec les titres comme clés
print(len(mesures))
print(mesures[0])

# Tiret 4
print("Bonus - Tiret 4")
# Pandas transforme directement la liste de dictionnaires en tableau : les clés deviennent les titres des colonnes
dataJson = pd.DataFrame(mesures)
print(dataJson.shape)
print(dataJson.columns.tolist())
print(dataJson.head())
# Les métadonnées sont mises sous forme de tableau à deux colonnes : la clé et sa valeur
metadataJsonTableau = pd.DataFrame(list(metadataJson.items()), columns = ["cle", "valeur"])
print(metadataJsonTableau)
# On enregistre comme pour le C.S.V. : mesures en Excel, métadonnées en C.S.V. (encodage utf-8)
dataJson.to_excel("data/infoclimat_json.xlsx", index = False)
metadataJsonTableau.to_csv("data/metadata_json.csv", encoding = "utf-8", index = False)


# Conclusion du bonus
print("Conclusion du bonus")
print ("Le J.S.O.N. est plus simple à traiter que le C.S.V. : les données sont déjà structurées (clés et valeurs), donc il n'y a ni découpage manuel, ni lignes à isoler.")