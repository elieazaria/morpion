"""
generator.py — Générateur de dataset Morpion via Minimax Alpha-Bêta
ISPM — Hackathon ML — Master 1 S1

Génère tous les états valides du plateau où c'est au tour de X,
labellise chaque état via Minimax (jeu parfait) et exporte en CSV.
"""

import pandas as pd
import os

# ─────────────────────────────────────────────
# Constantes
# ─────────────────────────────────────────────
EMPTY = 0
X = 1
O = -1

WINNING_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),   # lignes
    (0, 3, 6), (1, 4, 7), (2, 5, 8),   # colonnes
    (0, 4, 8), (2, 4, 6),              # diagonales
]


# ─────────────────────────────────────────────
# Fonctions utilitaires
# ─────────────────────────────────────────────
def check_winner(board):
    """Retourne X (1), O (-1) ou None si pas encore de gagnant."""
    for a, b, c in WINNING_LINES:
        if board[a] == board[b] == board[c] and board[a] != EMPTY:
            return board[a]
    return None


def is_terminal(board):
    """Vrai si la partie est terminée (victoire ou plateau plein)."""
    return check_winner(board) is not None or all(c != EMPTY for c in board)


def get_empty_cells(board):
    return [i for i, c in enumerate(board) if c == EMPTY]


# ─────────────────────────────────────────────
# Minimax avec élagage Alpha-Bêta
# ─────────────────────────────────────────────
def minimax(board, is_maximizing, alpha, beta, memo={}):
    """
    Minimax avec Alpha-Bêta pruning et mémoïsation.
    - Maximisant = X (cherche +1)
    - Minimisant = O (cherche -1)
    Retourne : +1 (X gagne), -1 (O gagne), 0 (nulle)
    """
    key = (tuple(board), is_maximizing)
    if key in memo:
        return memo[key]

    winner = check_winner(board)
    if winner == X:
        return 1
    if winner == O:
        return -1
    if all(c != EMPTY for c in board):
        return 0

    if is_maximizing:
        best = -2
        for i in get_empty_cells(board):
            board[i] = X
            score = minimax(board, False, alpha, beta, memo)
            board[i] = EMPTY
            best = max(best, score)
            alpha = max(alpha, best)
            if beta <= alpha:
                break
        memo[key] = best
        return best
    else:
        best = 2
        for i in get_empty_cells(board):
            board[i] = O
            score = minimax(board, True, alpha, beta, memo)
            board[i] = EMPTY
            best = min(best, score)
            beta = min(beta, best)
            if beta <= alpha:
                break
        memo[key] = best
        return best


# ─────────────────────────────────────────────
# Encodage plateau → features
# ─────────────────────────────────────────────
def encode_board(board):
    """
    Encode un plateau en 18 features binaires :
    c0_x, c0_o, c1_x, c1_o, ..., c8_x, c8_o
    """
    features = {}
    for i in range(9):
        features[f"c{i}_x"] = 1 if board[i] == X else 0
        features[f"c{i}_o"] = 1 if board[i] == O else 0
    return features


def is_valid_board(board):
    """
    Vérifie qu'un plateau est valide :
    - count(X) == count(O)  → c'est au tour de X
    - count(X) == count(O) + 1  → ce serait au tour de O, on exclut
    - Pas deux gagnants simultanés
    - Si X a gagné, c'est qu'O n'a pas encore joué après → invalide si count(X) != count(O)+1
    """
    nx = board.count(X)
    no = board.count(O)

    # C'est au tour de X seulement si nx == no
    if nx != no:
        return False

    # Vérifier cohérence : pas de victoire déjà présente
    # (si X a déjà gagné, la partie est finie, X ne joue plus)
    winner = check_winner(board)
    if winner is not None:
        return False  # état terminal, pas "au tour de X"

    return True


# ─────────────────────────────────────────────
# Génération récursive de tous les états valides
# ─────────────────────────────────────────────
def generate_all_states():
    """
    Génère tous les états valides où c'est au tour de X.
    Utilise une approche par enumération avec backtracking.
    """
    records = []
    seen = set()
    memo = {}

    def recurse(board, turn):
        key = tuple(board)

        if is_terminal(board):
            return

        # Si c'est le tour de X, enregistrer l'état
        if turn == X and key not in seen:
            nx = board.count(X)
            no = board.count(O)
            if nx == no:  # validation : tour de X
                seen.add(key)
                outcome = minimax(board[:], True, -2, 2, memo)
                row = encode_board(board)
                row["x_wins"] = 1 if outcome == 1 else 0
                row["is_draw"] = 1 if outcome == 0 else 0
                records.append(row)

        # Explorer les coups suivants
        for i in get_empty_cells(board):
            board[i] = turn
            recurse(board, O if turn == X else X)
            board[i] = EMPTY

    # Démarrer avec plateau vide, X commence
    recurse([EMPTY] * 9, X)
    return records


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  ISPM — Hackathon ML — Générateur Dataset Morpion")
    print("=" * 55)
    print("\n[1/3] Génération de tous les états valides (tour de X)...")

    records = generate_all_states()
    print(f"      → {len(records)} états générés.")

    print("\n[2/3] Construction du DataFrame...")
    cols = [f"c{i}_x" for i in range(9)] + [f"c{i}_o" for i in range(9)]
    cols += ["x_wins", "is_draw"]
    df = pd.DataFrame(records, columns=cols)

    # Statistiques rapides
    print(f"\n      Distribution des cibles :")
    print(f"        x_wins = 1 : {df['x_wins'].sum():>5} ({df['x_wins'].mean()*100:.1f}%)")
    print(f"        x_wins = 0 : {(1-df['x_wins']).sum():>5} ({(1-df['x_wins'].mean())*100:.1f}%)")
    print(f"        is_draw = 1: {df['is_draw'].sum():>5} ({df['is_draw'].mean()*100:.1f}%)")
    print(f"        is_draw = 0: {(1-df['is_draw']).sum():>5} ({(1-df['is_draw'].mean())*100:.1f}%)")

    print("\n[3/3] Export CSV vers ressources/dataset.csv ...")
    os.makedirs("ressources", exist_ok=True)
    df.to_csv("ressources/dataset.csv", index=False)
    print(f"      ✓ Fichier sauvegardé ({df.shape[0]} lignes × {df.shape[1]} colonnes)")
    print("\nTerminé !")
