"""
Rank aggregation: Borda Count, Minimax Regret, Kemeny-Young
Usage: python rank.py place1.csv
"""

import csv
import sys
from itertools import permutations


def load_rankings(path):
    """Returns (places, voters, rankings) where rankings[place][voter] = rank."""
    with open(path) as f:
        reader = csv.reader(f)
        header = next(reader)
        voters = header[1:]
        places = []
        rankings = {}
        for row in reader:
            place = row[0].strip()
            places.append(place)
            rankings[place] = {voters[i]: int(row[i + 1]) for i in range(len(voters))}
    return places, voters, rankings


# ---------------------------------------------------------------------------
# Algorithm 1: Borda Count
# ---------------------------------------------------------------------------

def borda(places, voters, rankings):
    scores = {p: sum(rankings[p][v] for v in voters) for p in places}
    return sorted(places, key=lambda p: scores[p]), scores


# ---------------------------------------------------------------------------
# Algorithm 2: Minimax Regret (worst rank any voter gave each place)
# ---------------------------------------------------------------------------

def minimax_regret(places, voters, rankings):
    scores = {p: max(rankings[p][v] for v in voters) for p in places}
    return sorted(places, key=lambda p: scores[p]), scores


# ---------------------------------------------------------------------------
# Algorithm 3: Kemeny-Young
# ---------------------------------------------------------------------------

def kemeny_young(places, voters, rankings):
    # Precompute pairwise preference matrix: pref[a][b] = number of voters who prefer a over b
    pref = {a: {b: 0 for b in places} for a in places}
    for a in places:
        for b in places:
            if a != b:
                for v in voters:
                    if rankings[a][v] < rankings[b][v]:
                        pref[a][b] += 1

    best_score = -1
    best_order = None

    for perm in permutations(places):
        score = 0
        for i in range(len(perm)):
            for j in range(i + 1, len(perm)):
                score += pref[perm[i]][perm[j]]
        if score > best_score:
            best_score = score
            best_order = perm

    return list(best_order), best_score


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def print_ranking(title, ordered, scores, score_label):
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")
    print(f"  {'#':<4} {'Place':<45} {score_label}")
    print(f"  {'─'*3} {'─'*44} {'─'*10}")
    for i, place in enumerate(ordered, 1):
        print(f"  {i:<4} {place:<45} {scores[place]}")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "place1.csv"
    places, voters, rankings = load_rankings(path)

    print(f"\nLoaded {len(places)} places, {len(voters)} voters: {', '.join(voters)}")

    borda_order, borda_scores = borda(places, voters, rankings)
    print_ranking("BORDA COUNT  (lower = more preferred)", borda_order, borda_scores, "sum of ranks")

    mm_order, mm_scores = minimax_regret(places, voters, rankings)
    print_ranking("MINIMAX REGRET  (lower = nobody hates it as much)", mm_order, mm_scores, "worst rank")

    ky_order, ky_score = kemeny_young(places, voters, rankings)
    # For display, annotate each place with its position in the Kemeny-Young order
    ky_pos = {place: i + 1 for i, place in enumerate(ky_order)}
    print_ranking("KEMENY-YOUNG  (optimal pairwise consensus)", ky_order, ky_pos, "position")
    print(f"\n  Total Kemeny score: {ky_score}")

    # Summary comparison table
    print(f"\n{'─' * 60}")
    print("  SUMMARY COMPARISON")
    print(f"{'─' * 60}")
    print(f"  {'Place':<45} {'Borda':>6} {'Minimax':>8} {'Kemeny':>7}")
    print(f"  {'─'*44} {'─'*6} {'─'*8} {'─'*7}")
    # Sort by average rank across the three methods for a neutral display order
    avg_rank = lambda p: (borda_order.index(p) + mm_order.index(p) + ky_order.index(p)) / 3
    for place in sorted(places, key=avg_rank):
        b = borda_order.index(place) + 1
        m = mm_order.index(place) + 1
        k = ky_order.index(place) + 1
        print(f"  {place:<45} #{b:<5} #{m:<7} #{k:<6}")
    print()


if __name__ == "__main__":
    main()
