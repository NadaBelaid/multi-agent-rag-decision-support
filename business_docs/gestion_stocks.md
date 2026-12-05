# Procédure de gestion des stocks et du réapprovisionnement

Document interne – Direction supply chain. Version 2.4.

## Réapprovisionnement fondé sur la prévision

Les commandes aux fournisseurs sont calculées à partir de la prévision de ventes des 14 prochains jours produite par le modèle validé par l'équipe data. Lorsque la prévision d'une catégorie dépasse de plus de 8 % les ventes des 14 derniers jours, les quantités commandées et le stock de sécurité doivent être relevés dans la même proportion. Lorsque la prévision est inférieure de plus de 8 %, les commandes sont réduites pour éviter le surstock.

## Stock de sécurité

Le stock de sécurité standard couvre 5 jours de ventes prévues pour les produits secs (GROCERY I, BEVERAGES, CLEANING, HOME CARE, PERSONAL CARE). Pour les produits frais (PRODUCE, DAIRY, BREAD/BAKERY, MEATS, POULTRY), la couverture ne doit pas dépasser 3 jours afin de limiter la casse. Le stock de sécurité est majoré de 20 % pendant les 7 jours précédant un jour férié national.

## Détection des ruptures

Une catégorie qui affiche des ventes nulles plus de 5 % des jours d'ouverture d'un magasin est présumée en rupture de stock récurrente. Le responsable du magasin doit déclencher un audit de rupture sous 7 jours : vérification des niveaux de stock informatique et physique, des délais fournisseurs et du respect du plan de commande.

## Qualité de la prévision

Le modèle de prévision n'est utilisé pour le réapprovisionnement automatique que s'il fait mieux qu'une méthode naïve saisonnière (même jour de la semaine précédente) sur un backtest d'au moins 3 périodes. Son erreur (WAPE) est suivie chaque mois ; une dégradation de plus de 5 points déclenche un réentraînement.

## Produits périssables

Les excédents de produits frais identifiés à J-2 de la date limite peuvent faire l'objet d'un déstockage, dans la limite de remise prévue par la politique promotionnelle pour les produits frais.
