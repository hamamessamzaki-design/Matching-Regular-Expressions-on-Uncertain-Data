"""
Matching Regular Expressions on Uncertain Data
J. A. Gil and S. Santini, Algorithmica 84, 532-564 (2022), doi:10.1007/s00453-021-00906-8
Implementation for: Introduction to Theoretical Computer Science, Phase 2.
Author: Fares Essam Zaki (ID 24030287).   Run:  python regex_uncertain.py

THE PAPER IN SHORT
 Problem   : detectors (audio, video, ...) do not give one symbol per position but a
             probability distribution nu[k][a] = P(k-th symbol is a). Given a regular
             expression phi, find the sub-string that most likely matches it, and the
             probability that some sub-string matches.
 Step 1    : phi -> NFA (Thompson). Exact matching = path finding in the Cartesian graph:
             vertices (q, k) = NFA state q after k symbols; symbol edge (q,k)->(q',k+1);
             epsilon edge (q,k)->(q',k).  Theorem 1: w matches phi iff there is a path
             (q0,0) -> (final, len(w)).  Sub-string w[i:j]: path (q0,i) -> (final,j).
 Step 2    : uncertainty. A hidden string comes from a Markov chain and a noisy channel;
             we only see nu. Plain probabilities favour SHORT strings (each symbol
             multiplies by a number < 1), so the score removes the prior:
                 L(i,j) = sum over k of log2( |Sigma| * nu[k][a_k] )        (Eq. 26)
             (log base 2 reproduces the paper's numbers, e.g. 0.68 + log2(0.02) = -4.96).
 Step 3    : estimation. Weighted Cartesian graph: advance one symbol at a time, keep the
             best score per state, follow epsilon edges, and start a new path whenever the
             start state has a negative score. The best final state is the strongly
             optimal match (Theorem 3).
 Step 4    : probability that a sub-string matches (Eq. 43), and that at least one does:
             P = 1 - product(1 - P[i,j])  (Eq. 47).
 Step 5    : infinite streams. Deciding weak optimality is undecidable (Theorem 4) but
             decidable with probability 1 if each symbol has probability 0 infinitely
             often (Theorem 5).
 Limits    : evaluated with analytical examples; assumes independent, equiprobable
             symbols a priori; the naive version builds the whole graph; for expressions
             that match short strings (a*) the probability test saturates near 1.
NOTES ON THIS CODE
 - Regex syntax: symbols, concatenation, *, union '+' (or '|'), parentheses, 'ε', 'η'.
 - Probabilities track SETS of NFA states, so each string is counted once even when the
   NFA is ambiguous. best_match rejects expressions that accept the empty string.
"""
import math
from collections import deque

# ---------------- regex -> NFA (Thompson), parsed and built in one pass ----------------
class NFA:
    def __init__(self):
        self.sym, self.eps = [], []            # sym[q] = [(a, q')], eps[q] = [q']
        self.start = self.final = None

    def state(self):
        self.sym.append([]); self.eps.append([])
        return len(self.sym) - 1

def build_nfa(text):
    nfa, pos = NFA(), 0
    link = lambda a, b: nfa.eps[a].append(b)

    def arc(c):                                # one symbol, ε, or η (empty language)
        s, f = nfa.state(), nfa.state()
        if c == 'ε': link(s, f)
        elif c != 'η': nfa.sym[s].append((c, f))
        return s, f

    def wrap(s, f, loop=False):                # new start/end around a fragment
        ns, nf = nfa.state(), nfa.state()
        link(ns, s); link(f, nf)
        if loop: link(ns, nf); link(f, s)
        return ns, nf

    def expr():
        nonlocal pos
        s, f = term()
        while pos < len(text) and text[pos] in '+|':
            pos += 1
            s2, f2 = term()
            ns, nf = wrap(s, f)                # union: both branches
            link(ns, s2); link(f2, nf)
            s, f = ns, nf
        return s, f

    def term():                                # concatenation
        nonlocal pos
        res = None
        while pos < len(text) and text[pos] not in '+|)':
            s, f = factor()
            if res is None: res = (s, f)
            else: link(res[1], s); res = (res[0], f)
        return res or arc('ε')

    def factor():
        nonlocal pos
        s, f = atom()
        while pos < len(text) and text[pos] == '*':
            pos += 1
            s, f = wrap(s, f, loop=True)
        return s, f

    def atom():
        nonlocal pos
        if pos >= len(text) or text[pos] in '*)': raise ValueError('bad regex at %d' % pos)
        c = text[pos]; pos += 1
        if c != '(': return arc(c)
        r = expr()
        if pos >= len(text) or text[pos] != ')': raise ValueError('missing )')
        pos += 1
        return r

    nfa.start, nfa.final = expr()
    if pos != len(text): raise ValueError('unexpected ) at %d' % pos)
    return nfa

def closure(nfa, states):                      # epsilon closure
    seen, stack = set(states), list(states)
    while stack:
        for r in nfa.eps[stack.pop()]:
            if r not in seen: seen.add(r); stack.append(r)
    return frozenset(seen)

def step(nfa, states, a):                      # closure of the states reached by symbol a
    return closure(nfa, {r for q in states for (b, r) in nfa.sym[q] if b == a})

# ---------------- exact matching in the Cartesian graph (Section 3) ----------------
def matches(nfa, w):
    cur = closure(nfa, {nfa.start})
    for a in w: cur = step(nfa, cur, a)
    return nfa.final in cur

def substring_matches(nfa, w):                 # all (i, j), i < j, with w[i:j] matching
    out = []
    for i in range(len(w)):
        cur = closure(nfa, {nfa.start})
        for j in range(i, len(w)):
            cur = step(nfa, cur, w[j])
            if nfa.final in cur: out.append((i, j + 1))
    return out

def find_path(nfa, w):                         # BFS from (q0,0) to (final,len(w))
    src, dst, par, queue = (nfa.start, 0), (nfa.final, len(w)), {(nfa.start, 0): None}, deque([(nfa.start, 0)])
    while queue:
        q, k = queue.popleft()
        nxt = [(r, k, 'ε') for r in nfa.eps[q]]
        if k < len(w): nxt += [(r, k + 1, a) for a, r in nfa.sym[q] if a == w[k]]
        for r, k2, lab in nxt:
            if (r, k2) not in par: par[(r, k2)] = ((q, k), lab); queue.append((r, k2))
    if dst not in par: return None
    path, node = [], dst
    while node: path.append(node); node = par[node][0] if par[node] else None
    return path[::-1]

# ---------------- uncertain input (Sections 4-6): nu[k][a] = P(k-th symbol = a) ----------------
def best_match(nfa, nu, alphabet):
    """Most likely matching sub-string: (score, i, j, string) or None."""
    if nfa.final in closure(nfa, {nfa.start}): raise ValueError('expression accepts ε')
    S, cols, best = len(alphabet), [], None
    for k in range(len(nu) + 1):
        col = {}                               # state -> (score, start column, predecessor)
        if k:
            for q, (sc, st, _) in cols[k - 1].items():
                for a, r in nfa.sym[q]:
                    p = nu[k - 1].get(a, 0)
                    if p > 0 and sc + math.log2(S * p) > col.get(r, (-math.inf,))[0]:
                        col[r] = (sc + math.log2(S * p), st, (q, k - 1, a))
        if col.get(nfa.start, (-1,))[0] < 0: col[nfa.start] = (0.0, k, None)   # new path
        stack = list(col)
        while stack:                           # follow ε edges (weight 0)
            q = stack.pop()
            for r in nfa.eps[q]:
                if col[q][0] > col.get(r, (-math.inf,))[0] + 1e-12:
                    col[r] = (col[q][0], col[q][1], (q, k, 'ε')); stack.append(r)
        cols.append(col)
        if nfa.final in col and k > col[nfa.final][1] and (best is None or col[nfa.final][0] > best[0]):
            best = (col[nfa.final][0], col[nfa.final][1], k)
    if not best: return None
    word, node = [], (nfa.final, best[2])
    while cols[node[1]][node[0]][2]:
        q, k, a = cols[node[1]][node[0]][2]
        if a != 'ε': word.append(a)
        node = (q, k)
    return best[0], best[1], best[2], ''.join(reversed(word))

def substring_probs(nfa, nu):                  # P[i, j]: probability that sub-string i..j matches
    probs = {}
    for i in range(len(nu)):
        dist = {closure(nfa, {nfa.start}): 1.0}
        for k in range(i, len(nu)):
            new = {}
            for S_, p in dist.items():
                for a, pa in nu[k].items():
                    if pa > 0:
                        T = step(nfa, S_, a)
                        new[T] = new.get(T, 0.0) + p * pa
            dist = new
            probs[(i, k + 1)] = sum(p for S_, p in dist.items() if nfa.final in S_)
    return probs

def prob_at_least_one(nfa, nu):                # Eq. 47
    return 1 - math.prod(1 - p for p in substring_probs(nfa, nu).values())

# ---------------- demo and self-test ----------------
if __name__ == '__main__':
    import itertools, random, re
    nfa = build_nfa('(aba)*a*bb*')             # expression of the paper's Example I
    w = 'abaababb'
    assert matches(nfa, w) and not matches(nfa, 'aba') and matches(nfa, 'ab')
    assert (3, 7) in substring_matches(nfa, w) and find_path(nfa, w)
    print('Example I: %r matches; path length %d; sub-string abab at (3, 7)' % (w, len(find_path(nfa, w))))

    random.seed(1)                             # cross-check with Python's re module
    for _ in range(200):
        t = ''.join(random.choice('ab()*+') for _ in range(random.randint(1, 8)))
        try: n = build_nfa(t)
        except ValueError: continue
        try: py = re.compile(t.replace('+', '|'))
        except re.error: continue              # e.g. 'a**' is valid here but not in re
        for L in range(5):
            for s in map(''.join, itertools.product('ab', repeat=L)):
                assert matches(n, s) == bool(py.fullmatch(s)), (t, s)
    print('exact matching agrees with re on random expressions')

    nu = [{'a': .9, 'b': .1}, {'a': .2, 'b': .8}, {'a': .01, 'b': .99}, {'a': .9, 'b': .1},
          {'a': .1, 'b': .9}, {'a': .1, 'b': .9}, {'a': .3, 'b': .7}, {'a': .2, 'b': .8}]
    score, i, j, s = best_match(nfa, nu, 'ab')
    print('uncertain input (own values): best %r at %d..%d, L = %.2f' % (s, i, j, score))
    print('P(whole string) = %.4f   P(at least one sub-string) = %.4f'
          % (substring_probs(nfa, nu)[(0, len(nu))], prob_at_least_one(nfa, nu)))
