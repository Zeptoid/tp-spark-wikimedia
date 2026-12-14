"""crunch : 4 jobs sur les pages vues de Wikipédia FR (API RDD).

Soumission au cluster (le mode local[*] est interdit) :

    docker exec crunch-spark-master /opt/spark/bin/spark-submit \
        --master spark://spark-master:7077 /work/jobs/pages_fr.py 20261101

Données : /work/data/pageviews/<jour>/pageviews-<jour>-HH0000.gz (24 fichiers, telecharger.py).
Chaque ligne : « projet page vues 0 », ex. « fr.m Tour_Eiffel 231 0 ».
"""
import sys
import time
from operator import add

from pyspark import SparkConf, SparkContext

DATA = "/work/data/pageviews"
PROJETS = ("fr", "fr.m")            # Wikipédia FR desktop et mobile ; fr.b, fr.d, fr.wikt... exclus


def lire_ligne(ligne):
    """'fr.m Tour_Eiffel 231 0' -> [('Tour_Eiffel', 231)] ; [] si la ligne est hors périmètre."""
    if not ligne.startswith(("fr ", "fr.m ")):          # filtre rapide avant le split
        return []
    champs = ligne.split(" ")
    if len(champs) != 4:
        return []
    projet, page, vues, _ = champs
    if projet not in PROJETS or page == "-" or ":" in page:
        return []
    try:
        return [(page, int(vues))]
    except ValueError:
        return []


def nb_mots(titre):
    """Tour_Eiffel -> 2 (mots séparés par _, sans compter les _ doublés ou en bord)."""
    return len([mot for mot in titre.split("_") if mot])


def fmt(n):
    return f"{n:,}".replace(",", " ")


def main():
    if len(sys.argv) != 2 or not (sys.argv[1].isdigit() and len(sys.argv[1]) == 8):
        sys.exit("usage : pages_fr.py AAAAMMJJ   (ex. 20261101)")
    jour = sys.argv[1]

    sc = SparkContext(conf=SparkConf().setAppName(f"crunch-pages-fr-{jour}"))
    sc.setLogLevel("WARN")
    t0 = time.time()

    # 24 fichiers gzip (non découpables) -> 24 partitions, une par heure
    lignes = sc.textFile(f"{DATA}/{jour}/pageviews-{jour}-*.gz")

    # (page, vues) pour chaque projet fr / fr.m et chaque heure
    vues = lignes.flatMap(lire_ligne)

    # (page, vues du jour) : desktop + mobile + 24 heures additionnés ; resservi par les 4 jobs
    vues_par_page = vues.reduceByKey(add).cache()

    # Q1 : pages distinctes vues sur les 24 heures
    q1 = vues_par_page.count()

    # Q2 : vues au total sur ces pages
    q2 = vues_par_page.values().sum()

    # Q3 : les 10 articles les plus vus (à égalité, ordre alphabétique)
    q3 = vues_par_page.takeOrdered(10, key=lambda pv: (-pv[1], pv[0]))

    # Q4 : vues totales (et nombre d'articles) par nombre de mots du titre
    q4 = (vues_par_page
          .map(lambda pv: (nb_mots(pv[0]), (pv[1], 1)))
          .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
          .sortByKey()
          .collect())

    duree = time.time() - t0
    sc.stop()

    print()
    print("=" * 64)
    print(f" Wikipédia FR (fr + fr.m) du {jour[6:]}/{jour[4:6]}/{jour[:4]}, 24 heures")
    print("=" * 64)
    print(f"Q1. Pages distinctes vues       : {fmt(q1):>15}")
    print(f"Q2. Vues au total               : {fmt(q2):>15}")
    print()
    print("Q3. Les 10 articles les plus vus (desktop + mobile, 24 h)")
    for rang, (page, n) in enumerate(q3, 1):
        print(f"  {rang:>2}. {page:<42} {fmt(n):>12}")
    print()
    print("Q4. Vues par nombre de mots du titre")
    print(f"  {'mots':>4}  {'vues':>15}  {'part':>6}  {'articles':>11}")
    for mots, (n, articles) in q4:
        print(f"  {mots:>4}  {fmt(n):>15}  {100 * n / q2:>5.1f}%  {fmt(articles):>11}")
    print(f"  total {fmt(sum(n for _, (n, _) in q4)):>14}")
    print()
    print(f"Calcul : {duree:.0f} s")


if __name__ == "__main__":
    main()
