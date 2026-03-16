# Binôme : CATHELINE Enzo / CHEN Marc

#################################
# TD 4 : Minimax appliqué au Morpion
#################################


"""
Trame de code pour Minimax appliqué au Morpion
Modélisation :
- Joueur = chaîne de caractères : 'X' = IA, 'O' = Humain, ' ' = case vide
- Plateau = liste 2D. 
Par exemple, la liste [ ['X', 'O', 'X'], ['O', ' ', ' '], ['O', 'O', 'X'] ] représente le plateau :

 X | O | X
---+---+---
 O |   |
---+---+---
 O | O | X
"""

import math

#################################
# Fonctions utilitaires fournies
#################################

def initial_state():
    """Renvoie l'état initial du jeu"""
    return [[' '] * 3 for _ in range(3)]

def print_state(state):
    "Affiche le plateau de jeu dans l'état `state`"
    print()
    for i, ligne in enumerate(state):
        print(" " + " | ".join(ligne))
        if i < 2:
            print("---+---+---")
    print()


#######################################################################################
# Fonctions utiles au Minimax
# Ces fonctions sont applicables à n'importe quel jeu (leur signature est générique)
# Mais leur implémentation est spécifique au Morpion ici.
# Pour jouer à un autre jeu, il suffit de redéfinir ces fonctions.
#######################################################################################

def actions(state):
    """Renvoie la liste des actions possibles dans l'état `state`"""
    for i in range (3):
        for j in range(3):
            if state[i][j] == ' ':
                yield (i, j)
    pass

def result(state, player, action):
    """Retourne le nouvel état obtenu par application de l'action `action`
    par le joueur `player` dans l'état `state` (sans modifier `state`)."""
    i, j = action
    # Copie de la grille (on suppose state comme un tuple de tuples ou liste de listes)
    new_state = [list(row) for row in state]
    new_state[i][j] = player
    return tuple(tuple(row) for row in new_state)


def _winner(state):
    """Renvoie 'X' ou 'O' s'il y a un gagnant, sinon None."""
    lines = []

    # Lignes
    for i in range(3):
        lines.append([state[i][j] for j in range(3)])
    # Colonnes
    for j in range(3):
        lines.append([state[i][j] for i in range(3)])
    # Diagonales
    lines.append([state[d][d] for d in range(3)])
    lines.append([state[d][2 - d] for d in range(3)])

    for line in lines:
        if line[0] != ' ' and line[0] == line[1] == line[2]:
            return line[0]
    return None
def winner(state, player):
    """Renvoie True si le joueur `player` a gagné dans l'état `state`."""
    w = _winner(state)
    return w == player

def terminal_test(state):
    """Retourne True si l'état `state` est un noeud terminal."""
    # Victoire d'un joueur
    if _winner(state) is not None:
        return True
    # Grille pleine (match nul)
    for i in range(3):
        for j in range(3):
            if state[i][j] == ' ':
                return False
    return True


def utility(state):
    """Attribue une valeur à l'état `state` du point de vue de X (MAX)."""
    w = _winner(state)
    if w == 'X':
        return 1
    elif w == 'O':
        return -1
    else:
        return 0

############
# Minimax
############

# Astuce : vous pouvez utiliser la constante math.inf pour l'infini

def max_value(state):
    """Retourne la valeur de l'état `state` pour un noeud MAX (joueur 'X')."""
    if terminal_test(state):
        return utility(state)
    v = float('-inf')
    for a in actions(state):
        v = max(v, min_value(result(state, 'X', a)))
    return v


def min_value(state):
    """Retourne la valeur de l'état `state` pour un noeud MIN (joueur 'O')."""
    if terminal_test(state):
        return utility(state)
    v = float('inf')
    for a in actions(state):
        v = min(v, max_value(result(state, 'O', a)))
    return v


def minimax_decision(state):
    """Retourne la meilleure action pour le joueur MAX (l'IA, ici 'X') dans l'état `state`."""
    best_action = None
    best_value = float('-inf')
    for a in actions(state):
        v = min_value(result(state, 'X', a))
        if v > best_value:
            best_value = v
            best_action = a
    return best_action


######################
# Boucle principale
######################

def morpion():
    """
    Boucle principale du jeu de Morpion
    """
    state = initial_state()
    print("=== Morpion ===")
    print("Vous jouez 'O', l'IA joue 'X'.")
    
    print_state(state)
    print("Entrez votre coup sous la forme ligne colonne (0-2).")

    while not terminal_test(state):

        # Tour du joueur humain : saisie clavier
        ask_input = True

        while ask_input:
            try:
                user_input = input("Votre coup :").split()
                i, j = int(user_input[0]), int(user_input[1])
                if (i, j) in actions(state):
                    ask_input = False
                else:
                    print("Case occupée ou invalide.")
                    
            except (ValueError, IndexError):
                print("Format invalide. Entrez deux chiffres entre 0 et 2, séparés par un espace. Exemple : 1 2")

        state = result(state, 'O', (i, j))
        print_state(state)

        if terminal_test(state):
            break

        ai_action = minimax_decision(state)

        print(f"L'IA joue en {ai_action}")
        state = result(state, 'X', ai_action)

        print_state(state)

    # Résultat final
    if winner(state, 'O'):
        print("Vous avez gagné")
    elif winner(state, 'X'):
        print("L'IA a gagné")
    else:
        print("Match nul")


#################################
# Point d'entrée du programme
#################################

if __name__ == '__main__':
    morpion()