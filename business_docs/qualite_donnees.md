# Charte de qualité des données

Document interne – Équipe data & BI. Version 1.1.

## Détection des anomalies

Une valeur de ventes journalière supérieure à 3 fois la médiane glissante du magasin est considérée comme une anomalie à vérifier. Les anomalies peuvent provenir d'erreurs de saisie, de doubles remontées de caisse, de ventes exceptionnelles (commandes de professionnels) ou d'événements locaux.

## Traitement des anomalies

Chaque anomalie doit être qualifiée par le contrôle de gestion sous 10 jours ouvrés : erreur à corriger, ou événement réel à documenter. Les erreurs confirmées sont corrigées dans l'entrepôt de données et exclues de l'entraînement des modèles de prévision, afin de ne pas biaiser les prévisions futures.

## Traçabilité

Chaque indicateur publié dans les tableaux de bord doit pouvoir être recalculé à partir des données sources. Les rapports automatiques doivent indiquer la période couverte, la source des données et les limites connues de l'analyse.
