# Projet webcam traitement images

Petit projet de traitement d'image en temps réel avec webcam, réalisé avec Python et OpenCV. Il détecte les visages et ajoute des effets interactifs sur le thème de Noël.

## Fonctionnalités

- Capture webcam en direct avec détection par cascades de Haar
- Filtres : sépia et bordure rouge/verte
- Accessoires : chapeau, lunettes, barbe
- Flocons de neige animés
- Animation déclenchée par le sourire (renne ou Père Noël)
- Interface minimale avec contrôles à la souris

## Technologies

- Python 3
- OpenCV (`cv2`)
- NumPy

## Exécution en local

1. Installer les dépendances :
   ```bash
   pip install opencv-python numpy
   ```
2. Lancer l'application :
   ```bash
   cd code_source
   python3 main.py
   ```

Appuyez sur `q` ou `Esc` pour quitter.

## Structure du projet

- `code_source/main.py` : application principale
- `code_source/assets/` : images d'accessoires et d'effets
- `code_source/haarcascades/` : fichiers XML de détection (visage/yeux/sourire)
- `Rapport_Traitement_images.pdf` : rapport du projet
