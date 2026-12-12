# Puls-Events : assistant RAG de recommandation d'événements culturels

![Python](https://img.shields.io/badge/Python-3.11.9-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.2-1C3C3C?logo=langchain&logoColor=white)
![Mistral AI](https://img.shields.io/badge/Mistral_AI-devstral--small-FA520F?logo=mistralai&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-1.13-0467DF)
![FastAPI](https://img.shields.io/badge/FastAPI-0.128-009688?logo=fastapi&logoColor=white)
![Ragas](https://img.shields.io/badge/Ragas-0.4-6E56CF)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/tests-36-0A9EDC?logo=pytest&logoColor=white)

Assistant qui **répond en langage naturel aux questions sur les événements culturels
de Lille**, en s'appuyant sur les données OpenAgenda et en citant ses sources. Le
projet couvre la récupération des données, l'index vectoriel, la recherche hybride,
la génération avec un modèle Mistral, une API REST conteneurisée, des tests et une
évaluation de la qualité avec Ragas.

> Projet 7 de la formation **AI Engineer** d'OpenClassrooms.
> Le scénario (entreprise Puls-Events) est pédagogique.

## Sommaire

- [Contexte](#contexte)
- [Résultats](#résultats)
- [Architecture](#architecture)
- [API](#api)
- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Tests et évaluation](#tests-et-évaluation)
- [Limites](#limites)
- [Pistes d'amélioration](#pistes-damélioration)

## Contexte

Puls-Events développe une plateforme de recommandations culturelles et veut tester
un chatbot capable de répondre aux questions de ses utilisateurs. Un modèle de
langage seul ne connaît pas les événements locaux et peut en inventer.

La réponse retenue est un système **RAG** (Retrieval-Augmented Generation) : on
recherche d'abord les événements proches de la question, puis on demande au modèle
de répondre uniquement à partir d'eux.

Ce POC (preuve de concept) doit démontrer trois choses :

1. **la faisabilité technique**, de la récupération des données à la réponse ;
2. **la pertinence métier**, avec des réponses appuyées sur de vrais événements ;
3. **la qualité mesurée**, grâce à un jeu de questions annotées.

## Résultats

- **500 événements indexés**, sur les 16 366 que la source proposait pour Lille au
  moment de la collecte.
- **Une API REST documentée** : poser une question, reconstruire l'index, vérifier
  l'état du service.
- **36 tests automatisés**, avec 88,6 % des lignes de l'API couvertes.

La qualité des réponses est évaluée avec [Ragas](https://docs.ragas.io/) sur 10
questions annotées. Les livrables donnent deux séries de scores approximatifs :

| Métrique                 | Ce qu'elle mesure                                    | Rapport technique | Présentation |
| ------------------------ | ---------------------------------------------------- | ----------------- | ------------ |
| Fidélité (faithfulness)  | la réponse s'appuie-t-elle sur les documents ?       | 0,85              | 0,90         |
| Pertinence de la réponse | la réponse traite-t-elle la question ?               | 0,78              | 0,65         |
| Précision du contexte    | les documents retrouvés sont-ils utiles ?            | 0,72              | 0,60         |
| Rappel du contexte       | les informations nécessaires sont-elles retrouvées ? | 0,65              | 0,75         |

- **La fidélité est le point fort dans les deux cas** : le modèle reste proche des
  documents fournis, ce qui était l'objectif principal.
- **Les autres scores varient davantage**. Avec seulement 10 questions, ils donnent
  une tendance et non une mesure précise.

Exemple de recherche tiré du notebook, pour « Je cherche un concert de musique ce
week-end » :

| Rang | Événement retrouvé                                   | Lieu                 |
| ---- | ---------------------------------------------------- | -------------------- |
| 1    | [Concert] Molto Morbidi                              | maison Folie Moulins |
| 2    | Scène ouverte : Fais découvrir ta musique            | Le Musical           |
| 3    | Soirée vidéo : Woodstock                             | Le Musical           |

Le thème est bien compris, mais pas la date : voir les [limites](#limites).

## Architecture

```mermaid
flowchart TB
    subgraph Indexation
        A[OpenAgenda<br/>via OpenDataSoft] --> B[Un texte par événement<br/>titre, description, lieu]
        B --> C[Embeddings<br/>MiniLM multilingue, 384 dimensions]
        C --> D[(Index FAISS<br/>et métadonnées)]
    end
    subgraph Réponse
        Q[Question] --> E[Recherche FAISS<br/>2 x top_k candidats]
        D --> E
        E --> F[Reclassement hybride<br/>60 % sens, 40 % mots-clés]
        F --> G[Prompt LangChain<br/>et modèle Mistral]
        G --> H[Réponse et sources]
    end
```

| Choix                                   | Raison                                                                                   |
| --------------------------------------- | ---------------------------------------------------------------------------------------- |
| Un événement = un texte indexé          | les fiches sont courtes : les découper séparerait le titre, le lieu et la description     |
| `paraphrase-multilingual-MiniLM-L12-v2` | comprend le français, léger, s'exécute en local sans coût d'API                          |
| FAISS `IndexFlatL2`                     | recherche exacte, suffisamment rapide pour 500 vecteurs                                  |
| Reclassement hybride                    | combine la proximité de sens et la présence des mots de la question                      |
| `devstral-small-latest`, température 0  | bon rapport qualité / coût pour un POC, réponses plus stables                            |
| Prompt à règles strictes                | répondre seulement avec les documents, proposer des alternatives si l'information manque |

## API

| Méthode | Route      | Rôle                                                      |
| ------- | ---------- | --------------------------------------------------------- |
| `POST`  | `/ask`     | pose une question, renvoie la réponse et ses sources      |
| `POST`  | `/rebuild` | récupère les événements et reconstruit l'index            |
| `GET`   | `/health`  | indique si l'API répond et si le système RAG est chargé   |
| `GET`   | `/docs`    | documentation interactive (Swagger)                       |

Paramètres de `/ask` :

| Champ      | Obligatoire | Description                                             |
| ---------- | ----------- | ------------------------------------------------------- |
| `question` | oui         | 3 caractères minimum                                    |
| `top_k`    | non         | nombre d'événements transmis au modèle, de 1 à 10 (défaut 3) |
| `model`    | non         | `devstral-small`, seul modèle configuré                 |

Codes d'erreur : 400 (modèle inconnu), 422 (requête invalide), 500 (erreur interne),
503 (système RAG non chargé).

## Structure du projet

```
.
├── main.ipynb              # exploration, nettoyage et premier index
├── rag/
│   └── rag_system.py       # recherche, reclassement, génération, reconstruction
├── api/
│   ├── main.py             # application FastAPI et chargement du système
│   ├── routes.py           # routes /ask, /rebuild et /health
│   └── models.py           # validation des requêtes et des réponses
├── test/                   # tests de l'API et des modèles de données
├── eval_dataset.json       # 10 questions et réponses de référence
├── evaluate_rag.py         # évaluation avec Ragas
├── faiss_index.bin         # index vectoriel
├── faiss_metadata.pkl      # textes et métadonnées des événements
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── Rapport_technique.pdf   # choix techniques détaillés
└── OC_P7.pdf               # présentation (aussi au format .pptx)
```

## Installation

### Prérequis

| Outil                                                           | Version | Utilité                         |
| --------------------------------------------------------------- | ------- | ------------------------------- |
| [Python](https://www.python.org/downloads/release/python-3119/) | 3.11    | exécuter le projet              |
| Clé API [Mistral](https://console.mistral.ai/)                  |         | générer les réponses            |
| [Docker](https://docs.docker.com/get-docker/)                   | récent  | facultatif, lancer en conteneur |

Aucun GPU n'est nécessaire. L'index est fourni : inutile de le reconstruire pour
essayer l'assistant.

### 1. Cloner le dépôt

```bash
git clone https://github.com/Christophe-Ringot/OC_P7_Assistant_RAG_Evenements.git
cd OC_P7_Assistant_RAG_Evenements
```

### 2. Configurer sa clé Mistral

Créer ou remplacer le fichier `.env` à la racine avec **sa propre clé**, sans jamais
la publier :

```
MISTRAL_API_KEY=votre_cle
```

### 3. Installer les dépendances

```bash
python -m venv env
source env/bin/activate        # Windows : env\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

### Lancer l'API en local

Depuis la racine du projet :

```bash
uvicorn api.main:app --port 8000
```

Le premier démarrage télécharge le modèle d'embeddings. La documentation est ensuite
disponible sur `http://localhost:8000/docs`.

### Ou avec Docker

```bash
docker compose up --build
```

Le fichier `.env` est copié dans l'image : ne pas la publier sur un registre.

### Poser une question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Où écouter de la musique classique à Lille ?", "top_k": 5}'
```

Forme de la réponse :

```json
{
  "answer": "**[Titre]** - [Description] - Lieu : [lieu]",
  "sources": [{ "event_id": 12, "title": "Titre", "location": "Lille" }],
  "model_used": "devstral-small-latest",
  "nb_sources": 5,
  "question": "Où écouter de la musique classique à Lille ?"
}
```

## Tests et évaluation

Les tests remplacent le système RAG par une simulation : ils vérifient l'API sans clé
ni appel externe. Les outils de test ne sont pas dans `requirements.txt` :

```bash
pip install pytest==7.4.3 pytest-cov httpx
pytest
```

L'évaluation Ragas utilise le vrai système et consomme des appels à l'API Mistral :

```bash
python evaluate_rag.py
```

## Limites

- **Pas de prise en compte des dates** : elles ne figurent pas dans les textes
  indexés, et la collecte ne filtre pas par période. L'assistant ne peut donc pas
  répondre de façon fiable à « ce week-end », et peut proposer un événement passé.
- **Couverture partielle** : 500 événements, environ 3 % de ceux disponibles pour
  Lille.
- **Évaluation indicative** : 10 questions, des scores notés par un modèle identique à
  celui qui répond, et des résultats bruts non conservés dans le dépôt.
- **Recherche et génération non testées** : les tests couvrent l'API, pas l'indexation
  ni la qualité des réponses.
- **API non sécurisée** : aucune authentification, y compris sur `/rebuild`, et accès
  ouvert à toutes les origines. Elle est prévue pour une démonstration locale.
- **Pas de mémoire** : chaque question est traitée indépendamment des précédentes.

## Pistes d'amélioration

- Indexer les dates et filtrer par période, catégorie ou tarif avant la recherche.
- Indexer tous les événements de Lille et planifier la mise à jour de l'index.
- Passer à 50 questions annotées ou plus, et enregistrer chaque résultat Ragas.
- Tester la recherche et l'indexation sur un petit jeu de données fixe.
- Protéger l'API par une authentification et fournir la clé au conteneur seulement
  à l'exécution.
- Automatiser les tests et l'évaluation avec GitHub Actions.

## Auteur

**Christophe Ringot** : [GitHub](https://github.com/Christophe-Ringot) ·
[Hugging Face](https://huggingface.co/christophe-ringot)
