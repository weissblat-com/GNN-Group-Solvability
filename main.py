
'''

TOPIC
-------------------------------------
Learning solvability : H --> Solvable 
 

      

'''
import os
import sys
import random
import re
import pickle
import textwrap
import shutil
import csv
import gc
import ast

try: import winsound
except ImportError: winsound = None

from collections import deque, Counter
from copy import deepcopy
from pathlib import Path
from itertools import permutations

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.data import Data
from torch_geometric.nn import (GCNConv, GINConv, SAGEConv,
                                global_mean_pool, global_max_pool, global_add_pool)
from sklearn.metrics import (   confusion_matrix, roc_auc_score, balanced_accuracy_score,
                                normalized_mutual_info_score, roc_curve)
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from scipy.stats import t
from statsmodels.stats.multitest import multipletests


os.system('cls')

# deterministic 
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)






# Groups
# --------------------------------------------------------------
def Cn_raw_data(n, R, alt=False):

    def signed_mod(x):
        if x > n // 2: return x - n
        return x

    # group operation 
    def multiply(a, b): return (a + b) % n

    # generators 
    if alt == False : generators = [1, -1]
    # else            : generators = [1, -1, 2, -2]                    # TODO : changed at 2026-11-23
    else: generators = [g for g in [1, -1, 2, -2] if g % n != 0]

    # BALL (radius-R) - nodes of dis <= R plus their distances 
    identity    = 0
    ball        = {identity}
    queue       = deque([(identity, 0)])
    distances   = {identity: 0}
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for s in generators:
            w = multiply(v, s)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))
    nodes       = [(signed_mod(x),) for x in ball]
    nodes       = sorted(nodes)

    # EDGES 
    node_to_id  = {v: i for i, v in enumerate(nodes)}
    edges       = []
    for v in nodes:
        vm = v[0] % n
        for s in generators:
            wm = multiply(vm, s)
            w = (signed_mod(wm),)
            if w in node_to_id:
                edges.append([node_to_id[v], node_to_id[w]])

    signed_distances = {(signed_mod(x),): d for x, d in distances.items()}

    return nodes, edges, signed_distances

def Dn_raw_data(n, R, alt = False):

    # group operation 
    def multiply(x, y):
        a, b = x
        c, d = y
        return ((a + ((-1) ** b) * c) % n, (b + d) % 2)

    # generators 
    if alt == False : generators = [(1, 0), (n - 1, 0), (0, 1)]  # r, r^{-1}, s
    else            : generators = [(1, 0), (n - 1, 0), (0, 1), (1, 1)]  # r, r^{-1}, s, rs

    # ball (radius-R) 
    identity = (0, 0)
    ball = {identity}
    distances = {identity: 0}
    queue = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for s in generators:
            w = multiply(v, s)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))
    nodes = sorted(ball)
    node_to_id = {v: i for i, v in enumerate(nodes)}

    # edges 
    edges = []
    for v in nodes:
        for s in generators:
            w = multiply(v, s)
            if w in node_to_id:
                edges.append([node_to_id[v], node_to_id[w]])

    return nodes, edges, distances

def Q_raw_data(order, R, alt = False):

    N = order // 2
    half = order // 4

    # group operation     
    def multiply(x, y):
        i, eps = x
        j, delta = y
        if eps == 0 and delta == 0: return ((i + j) % N, 0)
        if eps == 0 and delta == 1: return ((i + j) % N, 1)
        if eps == 1 and delta == 0:return ((i - j) % N, 1)
        return ((i - j + half) % N, 0)

    # generating set (symmetric)  
    def inverse(x):
        i, eps = x
        if eps == 0: return ((-i) % N, 0)
        return ((i + half) % N, 1)
    a = (1, 0)
    b = (0, 1)
    c = multiply(a, b)
    if alt == False : generators = [a, inverse(a), b, inverse(b)]  # (symmetric)  
    else            : generators = [a, inverse(a), b, inverse(b), c, inverse(c)]


    # BALL (radius-R)  
    identity    = (0, 0) 
    ball        = {identity}
    distances   = {identity: 0}
    queue       = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for s in generators:
            w = multiply(v, s)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))
    nodes = sorted(ball)
    node_to_id = {v: i for i, v in enumerate(nodes)}

    # EDGES  
    edges = []
    for v in nodes:
        for s in generators:
            w = multiply(v, s)
            if w in node_to_id:
                edges.append([node_to_id[v], node_to_id[w]])

    return nodes, edges, distances

def Sn_raw_data(n, R, alt = False):

    # group operation 
    def compose(p, q):
        return tuple(p[q[i]] for i in range(n))

    # generating set 
    def inverse(p):
        inv = [0] * n
        for i, x in enumerate(p): inv[x] = i
        return tuple(inv)
    a = list(range(n)) ; a[0], a[1] = a[1], a[0] ; a = tuple(a)    # a = transposition (1 2)  
    b = tuple(list(range(1, n)) + [0])                             # b = cycle (1 2 ... n)  
    c = list(range(n)) ; c[1],c[2] = c[2],c[1] ; c = tuple(c)      # c = transposition (2 3) 

    # generators
    if alt == False : generators = [a, inverse(a), b, inverse(b)]
    else            : generators = [a, inverse(a), b, inverse(b), c]

    # BALL (radius R)
    identity    = tuple(range(n))
    ball        = {identity}
    distances   = {identity: 0}
    queue       = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for s in generators:
            w = compose(v, s)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))
    nodes = sorted(ball)
    node_to_id = {v: i for i, v in enumerate(nodes)}

    # EDGES 
    edges = []
    for v in nodes:
        for s in generators:
            w = compose(v, s)
            if w in node_to_id: 
                edges.append([node_to_id[v], node_to_id[w]])

    return nodes, edges, distances

def An_raw_data(n, R, alt=False):

    # group operation
    def compose(p, q): return tuple(p[q[i]] for i in range(n))

    # generators
    def inverse(p):
        inv = [0] * n
        for i, x in enumerate(p): inv[x] = i
        return tuple(inv)
    a = list(range(n)); a[0], a[1], a[2] = a[1], a[2], a[0]; a = tuple(a)  # a = (1 2 3)
    if n % 2 == 1: b = tuple(list(range(1, n)) + [0])                      # b = (1 2 ... n)
    else:
        b = list(range(n))
        for i in range(1, n - 1): b[i] = i + 1
        b[n - 1] = 1
        b = tuple(b)                                                       # b = (2 3 ... n)
    if n >= 4: c = list(range(n)); c[0], c[1], c[3] = c[1], c[3], c[0]; c = tuple(c)  # c = (1 2 4)

    # generating set 
    if alt == False : generators = [a, inverse(a), b, inverse(b)]
    else:
        if n == 3   : generators = [a, inverse(a)]
        else        : generators = [a, inverse(a), b, inverse(b), c, inverse(c)]


    # BALL (radius R)
    identity    = tuple(range(n))
    ball        = {identity}
    distances   = {identity: 0}
    queue       = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for s in generators:
            w = compose(v, s)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))
    nodes = sorted(ball)
    node_to_id = {v: i for i, v in enumerate(nodes)}

    # EDGES
    edges = []
    for v in nodes:
        for s in generators:
            w = compose(v, s)
            if w in node_to_id:
                edges.append([node_to_id[v], node_to_id[w]])

    return nodes, edges, distances

def PSL2p_raw_data(p, R, alt=False):

    # matrix ops in SL(2,p)
    def mat_mul(A, B):
        a, b, c, d = A
        e, f, g, h = B
        return ((a*e + b*g) % p, (a*f + b*h) % p, (c*e + d*g) % p, (c*f + d*h) % p)

    # canonical representative of {M, -M} in PSL(2,p)
    def canonical(M):
        neg_M = tuple((-x) % p for x in M)
        return min(M, neg_M)

    # multiplication in PSL(2,p)
    def multiply(A, B): return canonical(mat_mul(A, B))
        
    # generating set 
    def mat_inv(A): a, b, c, d = A ; return (d % p, (-b) % p, (-c) % p, a % p)
    def inverse(A): return canonical(mat_inv(A))
    I = canonical((1, 0, 0, 1))
    A = canonical((1, 1, 0, 1))
    B = canonical((1, 0, 1, 1))
    C = multiply(A, B)
    if alt == False : generators = [A, inverse(A), B, inverse(B)]
    else            : generators = [A, inverse(A), B, inverse(B), C, inverse(C)]
    generators = list(dict.fromkeys(generators))  # remove duplicates

    # BALL (radius R)
    ball = {I}
    distances = {I: 0}
    queue = deque([(I, 0)])
    while queue:
        g, d = queue.popleft()
        if d == R: continue
        for s in generators:
            h = multiply(g, s)
            if h not in ball:
                ball.add(h)
                distances[h] = d + 1
                queue.append((h, d + 1))
    nodes = sorted(ball)
    node_to_id = {v: i for i, v in enumerate(nodes)}

    # EDGES
    edges = []
    for g in nodes:
        for s in generators:
            h = multiply(g, s)
            if h in node_to_id:
                edges.append([node_to_id[g], node_to_id[h]])

    return nodes, edges, distances

def SL2_raw_data(p, R, alt=False):

    # group operation (matrix multiplication mod p) 
    def compose(A, B):
        a, b, c, d = A
        e, f, g, h = B
        return ((a*e + b*g) % p, (a*f + b*h) % p, (c*e + d*g) % p, (c*f + d*h) % p)

    
    # generating set 
    def inverse(A): a, b, c, d = A ; return (d % p, (-b) % p, (-c) % p, a % p) # inverse (det = 1) 
    identity = (1, 0, 0, 1)
    A = (1, 1, 0, 1)                  # [[1, 1], [0, 1]]
    B = (0, (-1) % p, 1, 0)           # [[0, -1], [1, 0]]
    C = compose(A, B)
    if alt == False : generators = [A, inverse(A), B, inverse(B)]
    else            : generators = [A, inverse(A), B, inverse(B), C, inverse(C)]
    generators = list(dict.fromkeys(generators))  # remove duplicates

    # BALL (radius R)
    ball = {identity}
    distances = {identity: 0}
    queue = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for s in generators:
            w = compose(v, s)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))
    nodes = sorted(ball)
    node_to_id = {node: i for i, node in enumerate(nodes)}

    # EDGES
    edges = []
    for v in nodes:
        for s in generators:
            w = compose(v, s)
            if w in node_to_id:
                edges.append([node_to_id[v], node_to_id[w]])

    return nodes, edges, distances


# Direct-Products 
# --------------------------------------------------------------
def CnxCm_raw_data(n, m, R, alt=False):

    def signed_mod(x, modulus):
        if x > modulus // 2:return x - modulus
        return x

    # generators
    if alt == False :   generators = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    else            :   generators = [  (1, 0), (-1, 0), (0, 1), (0, -1),
                                        (2, 0), (-2, 0), (0, 2), (0, -2)]
    # BALL (radius R)
    identity        = (0, 0)
    ball            = {identity}
    distances       = {identity: 0}
    queue           = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        x, y = v
        for dx, dy in generators:
            w = ((x + dx) % n, (y + dy) % m)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))
    nodes = [(signed_mod(x, n), signed_mod(y, m)) for x, y in ball]
    nodes = sorted(nodes, key=lambda v: (v[0], v[1]))
    node_to_id = {v: i for i, v in enumerate(nodes)}

    # EDGES
    edges = []
    for v in nodes:
        x, y = v
        xm, ym = x % n, y % m
        for dx, dy in generators:
            wm = ((xm + dx) % n, (ym + dy) % m)
            w = (signed_mod(wm[0], n), signed_mod(wm[1], m))
            if w in node_to_id:
                i, j = node_to_id[v], node_to_id[w]
                if i < j:
                    edges.append([i, j])

    signed_distances = {(signed_mod(x, n), signed_mod(y, m)): d for (x, y), d in distances.items()}

    return nodes, edges, signed_distances

def CnXDm_raw_data(n, m, R, alt=False):

    def signed_mod_n(x):
        return x - n if x > n // 2 else x

    def multiply(u, v):
        x, a, b = u
        y, c, d = v
        cyclic_part = (x + y) % n
        dihedral_part_a = (a + ((-1) ** b) * c) % m
        dihedral_part_b = (b + d) % 2
        return (cyclic_part, dihedral_part_a, dihedral_part_b)

    # generators
    if alt == False : generators = [(1, 0, 0), (n - 1, 0, 0), (0, 1, 0), (0, m - 1, 0), (0, 0, 1)]  # C_n, D_m
    else            : generators = [(1, 0, 0), (n - 1, 0, 0), (2, 0, 0), (n - 2, 0, 0), (0, 1, 0), (0, m - 1, 0), (0, 0, 1), (0, 1, 1)]  # C_n alt, D_m alt
    
    # BALL (radius R)
    identity = (0, 0, 0)
    ball = {identity}
    distances = {identity: 0}
    queue = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for generator in generators:
            w = multiply(v, generator)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))
    nodes = [(signed_mod_n(x), a, b) for x, a, b in ball]
    distances = {(signed_mod_n(x), a, b): dist for (x, a, b), dist in distances.items()}
    nodes = sorted(nodes)
    node_to_id = {node: i for i, node in enumerate(nodes)}

    # EDGES
    edges = []
    for v in nodes:
        x, a, b = v
        v_mod = (x % n, a, b)
        for generator in generators:
            w_mod = multiply(v_mod, generator)
            w = (signed_mod_n(w_mod[0]), w_mod[1], w_mod[2])
            if w in node_to_id:
                edges.append([node_to_id[v], node_to_id[w]])

    return nodes, edges, distances

def CnXQm_raw_data(n, m, R, alt=False):

    if m < 8 or m & (m - 1) != 0:
        raise ValueError("m must be a power of 2 and at least 8")

    N = m // 2
    half = m // 4

    def signed_mod(x):
        return x - n if x > n // 2 else x

    def multiply(u, v):
        x, i, eps = u
        y, j, delta = v
        cyclic_part = (x + y) % n
        if eps == 0 and delta == 0: quaternion_part = ((i + j) % N, 0)
        elif eps == 0 and delta == 1: quaternion_part = ((i + j) % N, 1)
        elif eps == 1 and delta == 0: quaternion_part = ((i - j) % N, 1)
        else: quaternion_part = ((i - j + half) % N, 0)
        return (cyclic_part, quaternion_part[0], quaternion_part[1])

    def quaternion_inverse(x):
        i, eps = x
        return ((-i) % N, 0) if eps == 0 else ((i + half) % N, 1)

    identity = (0, 0, 0)
    a = (1, 0)
    b = (0, 1)
    c = (1, 1)  # ab (for alt)
    a_inv = quaternion_inverse(a)
    b_inv = quaternion_inverse(b)
    c_inv = quaternion_inverse(c)

    # generators
    if alt == False:
        generators = [
            (1, 0, 0), (n - 1, 0, 0),
            (0, a[0], a[1]), (0, a_inv[0], a_inv[1]),
            (0, b[0], b[1]), (0, b_inv[0], b_inv[1])
        ]
    else:
        generators = [
            (1, 0, 0), (n - 1, 0, 0), (2, 0, 0), (n - 2, 0, 0),
            (0, a[0], a[1]), (0, a_inv[0], a_inv[1]),
            (0, b[0], b[1]), (0, b_inv[0], b_inv[1]),
            (0, c[0], c[1]), (0, c_inv[0], c_inv[1])
        ]

    # BALL (radius R)
    ball = {identity}
    distances = {identity: 0}
    queue = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for s in generators:
            w = multiply(v, s)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))

    nodes = [(signed_mod(x), i, eps) for x, i, eps in ball]
    nodes = sorted(nodes)
    node_to_id = {v: i for i, v in enumerate(nodes)}

    # EDGES
    edges = []
    for v in nodes:
        x, i, eps = v
        v_mod = (x % n, i, eps)
        for s in generators:
            w_mod = multiply(v_mod, s)
            w = (signed_mod(w_mod[0]), w_mod[1], w_mod[2])
            if w in node_to_id:
                edges.append([node_to_id[v], node_to_id[w]])

    signed_distances = {(signed_mod(x), i, eps): d for (x, i, eps), d in distances.items()}

    return nodes, edges, signed_distances

def CnXAm_raw_data(n, m, R, alt=False):

    if n < 1:
        raise ValueError("n must be at least 1")
    if m < 4:
        raise ValueError("m must be at least 4")

    identity_permutation = tuple(range(m))
    identity = (0, identity_permutation)

    def compose(p, q):
        return tuple(p[q[i]] for i in range(m))

    def inverse(p):
        inv = [0] * m
        for i, value in enumerate(p):
            inv[value] = i
        return tuple(inv)

    def multiply(u, v):
        x, p = u
        y, q = v
        return ((x + y) % n, compose(p, q))

    # generators of A_m
    a = list(range(m)); a[0], a[1], a[2] = a[1], a[2], a[0]; a = tuple(a)  # (1 2 3)
    if m % 2 == 1:
        b = tuple(list(range(1, m)) + [0])  # (1 2 ... m)
    else:
        b = list(range(m))
        for i in range(1, m - 1): b[i] = i + 1
        b[m - 1] = 1
        b = tuple(b)  # (2 3 ... m)
    if m >= 4:
        c = list(range(m)); c[0], c[1], c[3] = c[1], c[3], c[0]; c = tuple(c)  # (1 2 4)

    a_inv = inverse(a)
    b_inv = inverse(b)
    c_inv = inverse(c) if m >= 4 else None

    # generators of the product
    if alt == False:
        generators = [
            (1 % n, identity_permutation), ((-1) % n, identity_permutation),
            (0, a), (0, a_inv), (0, b), (0, b_inv)
        ]
    else:
        if m == 3:
            generators = [
                (1 % n, identity_permutation), ((-1) % n, identity_permutation),
                (2 % n, identity_permutation), ((-2) % n, identity_permutation),
                (0, a), (0, a_inv)
            ]
        else:
            generators = [
                (1 % n, identity_permutation), ((-1) % n, identity_permutation),
                (2 % n, identity_permutation), ((-2) % n, identity_permutation),
                (0, a), (0, a_inv), (0, b), (0, b_inv), (0, c), (0, c_inv)
            ]
    generators = list(dict.fromkeys(generators))

    # BALL (radius R)
    ball = {identity}
    distances = {identity: 0}
    queue = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for s in generators:
            w = multiply(v, s)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))

    nodes = sorted(ball)
    node_to_id = {v: i for i, v in enumerate(nodes)}

    # EDGES
    edges = []
    for v in nodes:
        for s in generators:
            w = multiply(v, s)
            if w in node_to_id:
                edges.append([node_to_id[v], node_to_id[w]])

    return nodes, edges, distances

def CnXSm_raw_data(n, m, R, alt=False):

    if n < 1:
        raise ValueError("n must be at least 1")
    if m < 2:
        raise ValueError("m must be at least 2")

    identity_permutation = tuple(range(m))
    identity = (0, identity_permutation)

    def compose(p, q):
        return tuple(p[q[i]] for i in range(m))

    def inverse(p):
        inv = [0] * m
        for i, value in enumerate(p):
            inv[value] = i
        return tuple(inv)

    def multiply(u, v):
        x, p = u
        y, q = v
        return ((x + y) % n, compose(p, q))

    # generators of S_m
    a = list(range(m)); a[0], a[1] = a[1], a[0]; a = tuple(a)  # (1 2)
    b = tuple(list(range(1, m)) + [0])  # (1 2 ... m)
    c = list(range(m)); c[1], c[2] = c[2], c[1]; c = tuple(c)  # (2 3)

    a_inv = inverse(a)
    b_inv = inverse(b)

    # generators of the product
    if alt == False:
        generators = [
            (1 % n, identity_permutation), ((-1) % n, identity_permutation),
            (0, a), (0, a_inv), (0, b), (0, b_inv)
        ]
    else:
        generators = [
            (1 % n, identity_permutation), ((-1) % n, identity_permutation),
            (2 % n, identity_permutation), ((-2) % n, identity_permutation),
            (0, a), (0, a_inv), (0, b), (0, b_inv), (0, c)
        ]
    generators = list(dict.fromkeys(generators))

    # BALL (radius R)
    ball = {identity}
    distances = {identity: 0}
    queue = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for generator in generators:
            w = multiply(v, generator)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))

    nodes = sorted(ball)
    node_to_id = {node: i for i, node in enumerate(nodes)}

    # EDGES
    edges = []
    for v in nodes:
        for generator in generators:
            w = multiply(v, generator)
            if w in node_to_id:
                edges.append([node_to_id[v], node_to_id[w]])

    return nodes, edges, distances

def DnXSm_raw_data(n, m, R, alt=False):

    if n < 2:
        raise ValueError("n must be at least 2")
    if m < 3:
        raise ValueError("m must be at least 3")

    identity_permutation = tuple(range(m))
    identity = (0, 0, identity_permutation)

    def compose(p, q):
        return tuple(p[q[i]] for i in range(m))

    def permutation_inverse(p):
        inv = [0] * m
        for i, value in enumerate(p):
            inv[value] = i
        return tuple(inv)

    def multiply(u, v):
        a, b, p = u
        c, d, q = v
        dihedral_a = (a + ((-1) ** b) * c) % n
        dihedral_b = (b + d) % 2
        symmetric_part = compose(p, q)
        return dihedral_a, dihedral_b, symmetric_part

    # generators of D_n
    r = (1, 0, identity_permutation)
    r_inv = (n - 1, 0, identity_permutation)
    s = (0, 1, identity_permutation)
    rs = (1, 1, identity_permutation)

    # generators of S_m
    transposition = list(range(m)); transposition[0], transposition[1] = transposition[1], transposition[0]; transposition = tuple(transposition)
    cycle = tuple(list(range(1, m)) + [0])
    cycle_inv = permutation_inverse(cycle)
    c = list(range(m)); c[1], c[2] = c[2], c[1]; c = tuple(c)  # (2 3)

    # generators of the product
    if alt == False:
        generators = [
            r, r_inv, s,
            (0, 0, transposition), (0, 0, cycle), (0, 0, cycle_inv)
        ]
    else:
        generators = [
            r, r_inv, s, rs,
            (0, 0, transposition), (0, 0, cycle), (0, 0, cycle_inv), (0, 0, c)
        ]
    generators = list(dict.fromkeys(generators))

    # BALL (radius R)
    ball = {identity}
    distances = {identity: 0}
    queue = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for generator in generators:
            w = multiply(v, generator)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))

    nodes = sorted(ball)
    node_to_id = {v: i for i, v in enumerate(nodes)}

    # EDGES
    edges = []
    for v in nodes:
        for generator in generators:
            w = multiply(v, generator)
            if w in node_to_id:
                edges.append([node_to_id[v], node_to_id[w]])

    return nodes, edges, distances

def DnXAm_raw_data(n, m, R, alt=False):

    if n < 2:
        raise ValueError("n must be at least 2")
    if m < 4:
        raise ValueError("m must be at least 4")

    identity_permutation = tuple(range(m))
    identity = (0, 0, identity_permutation)

    def compose(p, q):
        return tuple(p[q[i]] for i in range(m))

    def permutation_inverse(p):
        inv = [0] * m
        for i, value in enumerate(p):
            inv[value] = i
        return tuple(inv)

    def multiply(u, v):
        a, b, p = u
        c, d, q = v
        dihedral_a = (a + ((-1) ** b) * c) % n
        dihedral_b = (b + d) % 2
        alternating_part = compose(p, q)
        return dihedral_a, dihedral_b, alternating_part

    # generators of D_n
    r = (1, 0, identity_permutation)
    r_inv = (n - 1, 0, identity_permutation)
    s = (0, 1, identity_permutation)
    rs = (1, 1, identity_permutation)

    # generators of A_m
    a_perm = list(range(m)); a_perm[0], a_perm[1], a_perm[2] = a_perm[1], a_perm[2], a_perm[0]; a_perm = tuple(a_perm)
    if m % 2 == 1:
        b_perm = tuple(list(range(1, m)) + [0])
    else:
        b_perm = list(range(m))
        for i in range(1, m - 1): b_perm[i] = i + 1
        b_perm[m - 1] = 1
        b_perm = tuple(b_perm)
    if m >= 4:
        c_perm = list(range(m)); c_perm[0], c_perm[1], c_perm[3] = c_perm[1], c_perm[3], c_perm[0]; c_perm = tuple(c_perm)

    a_inv = permutation_inverse(a_perm)
    b_inv = permutation_inverse(b_perm)
    c_inv = permutation_inverse(c_perm) if m >= 4 else None

    # generators of the product
    if alt == False:
        generators = [
            r, r_inv, s,
            (0, 0, a_perm), (0, 0, a_inv), (0, 0, b_perm), (0, 0, b_inv)
        ]
    else:
        if m == 3:
            generators = [
                r, r_inv, s, rs,
                (0, 0, a_perm), (0, 0, a_inv)
            ]
        else:
            generators = [
                r, r_inv, s, rs,
                (0, 0, a_perm), (0, 0, a_inv), (0, 0, b_perm), (0, 0, b_inv),
                (0, 0, c_perm), (0, 0, c_inv)
            ]
    generators = list(dict.fromkeys(generators))

    # BALL (radius R)
    ball = {identity}
    distances = {identity: 0}
    queue = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for generator in generators:
            w = multiply(v, generator)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))

    nodes = sorted(ball)
    node_to_id = {v: i for i, v in enumerate(nodes)}

    # EDGES
    edges = []
    for v in nodes:
        for generator in generators:
            w = multiply(v, generator)
            if w in node_to_id:
                edges.append([node_to_id[v], node_to_id[w]])

    return nodes, edges, distances

def QnXSm_raw_data(n, m, R, alt=False):

    if n < 8 or n & (n - 1) != 0:
        raise ValueError("n must be a power of 2 and at least 8")
    if m < 3:
        raise ValueError("m must be at least 3")

    N = n // 2
    half = n // 4

    identity_permutation = tuple(range(m))
    identity = (0, 0, identity_permutation)

    def compose(p, q):
        return tuple(p[q[k]] for k in range(m))

    def permutation_inverse(p):
        inv = [0] * m
        for k, value in enumerate(p):
            inv[value] = k
        return tuple(inv)

    def quaternion_multiply(x, y):
        i, eps = x
        j, delta = y
        if eps == 0 and delta == 0: return ((i + j) % N, 0)
        if eps == 0 and delta == 1: return ((i + j) % N, 1)
        if eps == 1 and delta == 0: return ((i - j) % N, 1)
        return ((i - j + half) % N, 0)

    def quaternion_inverse(x):
        i, eps = x
        return ((-i) % N, 0) if eps == 0 else ((i + half) % N, 1)

    def multiply(u, v):
        i, eps, p = u
        j, delta, q = v
        quaternion_part = quaternion_multiply((i, eps), (j, delta))
        symmetric_part = compose(p, q)
        return (quaternion_part[0], quaternion_part[1], symmetric_part)

    # generators of Q_n
    a = (1, 0)
    b = (0, 1)
    c = quaternion_multiply(a, b)
    a_inv = quaternion_inverse(a)
    b_inv = quaternion_inverse(b)
    c_inv = quaternion_inverse(c)

    # generators of S_m
    transposition = list(range(m)); transposition[0], transposition[1] = transposition[1], transposition[0]; transposition = tuple(transposition)
    cycle = tuple(list(range(1, m)) + [0])
    cycle_inv = permutation_inverse(cycle)
    c_sm = list(range(m)); c_sm[1], c_sm[2] = c_sm[2], c_sm[1]; c_sm = tuple(c_sm)

    # generators of the product
    if alt == False:
        generators = [
            (a[0], a[1], identity_permutation), (a_inv[0], a_inv[1], identity_permutation),
            (b[0], b[1], identity_permutation), (b_inv[0], b_inv[1], identity_permutation),
            (0, 0, transposition), (0, 0, cycle), (0, 0, cycle_inv)
        ]
    else:
        generators = [
            (a[0], a[1], identity_permutation), (a_inv[0], a_inv[1], identity_permutation),
            (b[0], b[1], identity_permutation), (b_inv[0], b_inv[1], identity_permutation),
            (c[0], c[1], identity_permutation), (c_inv[0], c_inv[1], identity_permutation),
            (0, 0, transposition), (0, 0, cycle), (0, 0, cycle_inv), (0, 0, c_sm)
        ]
    generators = list(dict.fromkeys(generators))

    # BALL (radius R)
    ball = {identity}
    distances = {identity: 0}
    queue = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for generator in generators:
            w = multiply(v, generator)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))

    nodes = sorted(ball)
    node_to_id = {v: i for i, v in enumerate(nodes)}

    # EDGES
    edges = []
    for v in nodes:
        for generator in generators:
            w = multiply(v, generator)
            if w in node_to_id:
                edges.append([node_to_id[v], node_to_id[w]])

    return nodes, edges, distances

def QnXAm_raw_data(n, m, R, alt=False):

    if n < 8 or n & (n - 1) != 0:
        raise ValueError("n must be a power of 2 and at least 8")
    if m < 4:
        raise ValueError("m must be at least 4")

    N = n // 2
    half = n // 4

    identity_permutation = tuple(range(m))
    identity = (0, 0, identity_permutation)

    def compose(p, q):
        return tuple(p[q[k]] for k in range(m))

    def permutation_inverse(p):
        inv = [0] * m
        for k, value in enumerate(p):
            inv[value] = k
        return tuple(inv)

    def quaternion_multiply(x, y):
        i, eps = x
        j, delta = y
        if eps == 0 and delta == 0: return ((i + j) % N, 0)
        if eps == 0 and delta == 1: return ((i + j) % N, 1)
        if eps == 1 and delta == 0: return ((i - j) % N, 1)
        return ((i - j + half) % N, 0)

    def quaternion_inverse(x):
        i, eps = x
        return ((-i) % N, 0) if eps == 0 else ((i + half) % N, 1)

    def multiply(u, v):
        i, eps, p = u
        j, delta, q = v
        quaternion_part = quaternion_multiply((i, eps), (j, delta))
        alternating_part = compose(p, q)
        return (quaternion_part[0], quaternion_part[1], alternating_part)

    # generators of Q_n
    a = (1, 0)
    b = (0, 1)
    c = quaternion_multiply(a, b)
    a_inv = quaternion_inverse(a)
    b_inv = quaternion_inverse(b)
    c_inv = quaternion_inverse(c)

    # generators of A_m
    alpha = list(range(m)); alpha[0], alpha[1], alpha[2] = alpha[1], alpha[2], alpha[0]; alpha = tuple(alpha)
    if m % 2 == 1:
        beta = tuple(list(range(1, m)) + [0])
    else:
        beta = list(range(m))
        for k in range(1, m - 1): beta[k] = k + 1
        beta[m - 1] = 1
        beta = tuple(beta)
    if m >= 4:
        gamma = list(range(m)); gamma[0], gamma[1], gamma[3] = gamma[1], gamma[3], gamma[0]; gamma = tuple(gamma)

    alpha_inv = permutation_inverse(alpha)
    beta_inv = permutation_inverse(beta)
    gamma_inv = permutation_inverse(gamma) if m >= 4 else None

    # generators of the product
    if alt == False:
        generators = [
            (a[0], a[1], identity_permutation), (a_inv[0], a_inv[1], identity_permutation),
            (b[0], b[1], identity_permutation), (b_inv[0], b_inv[1], identity_permutation),
            (0, 0, alpha), (0, 0, alpha_inv), (0, 0, beta), (0, 0, beta_inv)
        ]
    else:
        if m == 3:
            generators = [
                (a[0], a[1], identity_permutation), (a_inv[0], a_inv[1], identity_permutation),
                (b[0], b[1], identity_permutation), (b_inv[0], b_inv[1], identity_permutation),
                (c[0], c[1], identity_permutation), (c_inv[0], c_inv[1], identity_permutation),
                (0, 0, alpha), (0, 0, alpha_inv)
            ]
        else:
            generators = [
                (a[0], a[1], identity_permutation), (a_inv[0], a_inv[1], identity_permutation),
                (b[0], b[1], identity_permutation), (b_inv[0], b_inv[1], identity_permutation),
                (c[0], c[1], identity_permutation), (c_inv[0], c_inv[1], identity_permutation),
                (0, 0, alpha), (0, 0, alpha_inv), (0, 0, beta), (0, 0, beta_inv),
                (0, 0, gamma), (0, 0, gamma_inv)
            ]
    generators = list(dict.fromkeys(generators))

    # BALL (radius R)
    ball = {identity}
    distances = {identity: 0}
    queue = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for generator in generators:
            w = multiply(v, generator)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))

    nodes = sorted(ball)
    node_to_id = {v: i for i, v in enumerate(nodes)}

    # EDGES
    edges = []
    for v in nodes:
        for generator in generators:
            w = multiply(v, generator)
            if w in node_to_id:
                edges.append([node_to_id[v], node_to_id[w]])

    return nodes, edges, distances

def DnXQm_raw_data(n, m, R, alt=False):

    if n < 2:
        raise ValueError("n must be at least 2")
    if m < 8 or m & (m - 1) != 0:
        raise ValueError("m must be a power of 2 and at least 8")

    N = m // 2
    half = m // 4

    identity = (0, 0, 0, 0)

    def quaternion_multiply(x, y):
        i, eps = x
        j, delta = y
        if eps == 0 and delta == 0: return ((i + j) % N, 0)
        if eps == 0 and delta == 1: return ((i + j) % N, 1)
        if eps == 1 and delta == 0: return ((i - j) % N, 1)
        return ((i - j + half) % N, 0)

    def quaternion_inverse(x):
        i, eps = x
        return ((-i) % N, 0) if eps == 0 else ((i + half) % N, 1)

    def multiply(u, v):
        a, b, i, eps = u
        c, d, j, delta = v
        dihedral_a = (a + ((-1) ** b) * c) % n
        dihedral_b = (b + d) % 2
        quaternion_part = quaternion_multiply((i, eps), (j, delta))
        return (dihedral_a, dihedral_b, quaternion_part[0], quaternion_part[1])

    # generators of D_n
    r = (1, 0, 0, 0)
    r_inv = (n - 1, 0, 0, 0)
    s = (0, 1, 0, 0)
    rs = (1, 1, 0, 0)

    # generators of Q_m
    q = (1, 0)
    t = (0, 1)
    c = quaternion_multiply(q, t)
    q_inv = quaternion_inverse(q)
    t_inv = quaternion_inverse(t)
    c_inv = quaternion_inverse(c)

    # generators of the product
    if alt == False:
        generators = [
            r, r_inv, s,
            (0, 0, q[0], q[1]), (0, 0, q_inv[0], q_inv[1]),
            (0, 0, t[0], t[1]), (0, 0, t_inv[0], t_inv[1])
        ]
    else:
        generators = [
            r, r_inv, s, rs,
            (0, 0, q[0], q[1]), (0, 0, q_inv[0], q_inv[1]),
            (0, 0, t[0], t[1]), (0, 0, t_inv[0], t_inv[1]),
            (0, 0, c[0], c[1]), (0, 0, c_inv[0], c_inv[1])
        ]
    generators = list(dict.fromkeys(generators))

    # BALL (radius R)
    ball = {identity}
    distances = {identity: 0}
    queue = deque([(identity, 0)])
    while queue:
        v, d = queue.popleft()
        if d == R: continue
        for generator in generators:
            w = multiply(v, generator)
            if w not in ball:
                ball.add(w)
                distances[w] = d + 1
                queue.append((w, d + 1))

    nodes = sorted(ball)
    node_to_id = {v: i for i, v in enumerate(nodes)}

    # EDGES
    edges = []
    for v in nodes:
        for generator in generators:
            w = multiply(v, generator)
            if w in node_to_id:
                edges.append([node_to_id[v], node_to_id[w]])

    return nodes, edges, distances




# GNN 
# ---------------------------------------------------------
class GroupGCN(torch.nn.Module):

    def __init__(self, dim_input, dim_hidden, dim_output, dim_logits=2):

        super().__init__()

        # dimensions 
        self.input_dim      = dim_input
        self.hidden_dim     = dim_hidden
        self.gnn_output_dim = dim_output
        self.output_dim     = dim_logits

        # layers definition
        self.conv1  = GCNConv(dim_input, dim_hidden)   
        self.conv2  = GCNConv(dim_hidden, dim_output)
        self.lin1   = Linear(dim_output, dim_hidden)
        self.lin2   = Linear(dim_hidden, dim_logits)

    def forward(self, feature_mat, edge_index, batch):

        ''' options; gelu, relu '''

        node_embeddings_1   = F.gelu(self.conv1(feature_mat, edge_index))
        node_embeddings_2   = F.gelu(self.conv2(node_embeddings_1, edge_index))

        embedding           = global_mean_pool(node_embeddings_2, batch)
        embedding_gelu      = F.gelu(self.lin1(embedding))

        logits              = self.lin2(embedding_gelu)

        return logits

class GroupGCN_Ablation(torch.nn.Module):

    def __init__(self, dim_input, dim_hidden, dim_output,
                 dim_logits=2, num_layers=2,
                 pooling="mean", architecture="GCN"):

        super().__init__()

        self.input_dim = dim_input
        self.hidden_dim = dim_hidden
        self.gnn_output_dim = dim_output

        self.pooling = pooling
        self.convs = torch.nn.ModuleList()

        dims = ([dim_input] +
                [dim_hidden] * (num_layers - 1) +
                [dim_output])

        for i in range(num_layers):

            if architecture == "GCN":
                conv = GCNConv(dims[i], dims[i + 1])

            elif architecture == "SAGE":
                conv = SAGEConv(dims[i], dims[i + 1])

            elif architecture == "GIN":
                mlp = torch.nn.Sequential(
                    Linear(dims[i], dims[i + 1]),
                    torch.nn.ReLU(),
                    Linear(dims[i + 1], dims[i + 1])
                )
                conv = GINConv(mlp)

            else:
                raise ValueError("Unknown architecture")

            self.convs.append(conv)

        self.lin1 = Linear(dim_output, dim_hidden)
        self.lin2 = Linear(dim_hidden, dim_logits)

    def forward(self, feature_mat, edge_index, batch):

        x = feature_mat

        for conv in self.convs:
            x = F.gelu(conv(x, edge_index))

        if self.pooling == "mean":
            embedding = global_mean_pool(x, batch)
        elif self.pooling == "max":
            embedding = global_max_pool(x, batch)
        elif self.pooling == "sum":
            embedding = global_add_pool(x, batch)
        else:
            raise ValueError("Unknown pooling")

        embedding = F.gelu(self.lin1(embedding))

        return self.lin2(embedding)

def train_models(experiments, train_set, seed, model_type):   

        # max index 
        os.makedirs("folder/models", exist_ok=True)
        indices = [int(m.group(1)) for f in os.listdir("folder/models") if (m := re.fullmatch(r"model(\d+)\.pt", f))]
        i = max(indices, default=0)

        for exper in experiments:

            # para 
            dims, epochs, rate = exper

            # train model 
            print(f"\nmodel {dims}") 
            set_seed(seed)                                  # for choosing weights  
            model = model_type(dims[0], dims[1], dims[2])   # weights are chosen 
            # model = GroupGCN(dims[0], dims[1], dims[2])     # weights are chosen 
            # model = GroupGCNMeanMax(dims[0], dims[1], dims[2])
            model = train(model, train_set, epochs, rate)

            # save models para 
            model.epochs    = epochs
            model.rate      = rate

            # save model 
            i += 1
            torch.save(model, f"folder/models/model{i}.pt")

def train(model, train_set, epochs, rate):

    
    # loss function 
    num_negative = sum(label == 0 for _, label, _ in train_set)
    num_positive = sum(label == 1 for _, label, _ in train_set)
    class_weights = torch.tensor(
        [len(train_set) / (2 * num_negative), len(train_set) / (2 * num_positive)],
        dtype=torch.float,
        device=next(model.parameters()).device)
    loss_func = torch.nn.CrossEntropyLoss(weight=class_weights, reduction='sum')

    # Update model paras (after backpropagation)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    
    # training 
    model.train()
    model.train_losses = []
    for epoch in range(epochs):
        total_loss = 0.0
        for group_name, label, data in train_set:
            optimizer.zero_grad()
            data = data.to(next(model.parameters()).device)
            batch = torch.zeros(data.x.size(0),dtype=torch.long,device=data.x.device) 
            logits  = model(data.x, data.edge_index, batch )
            target  = torch.tensor([label], dtype=torch.long, device=logits.device )
            loss_func_value    = loss_func(logits, target)
            loss_func_value.backward()
            optimizer.step()
            total_loss += loss_func_value.item()

        average_loss = total_loss / len(train_set)
        model.train_losses.append(average_loss)
            
        # epoch scores  
        if epoch == 0 or (epoch + 1) % 10 == 0:
            auc, cm = scores_gnn(model, train_set)
            tn, fp, fn, tp = cm.ravel()
            BA = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
            print(f"Epoch {epoch+1:3d} | Loss: {average_loss:.4f} | BA: {BA:.3f} | AUC: {auc:.3f}")
            model.train()

    model.epochs = epochs

    return model

def valid(valid_set):

    results = []

    # Loop over saved models
    for filename in sorted(os.listdir("folder/models")):

        # model (load) 
        model = torch.load(f"folder/models/{filename}", weights_only=False)

        # para (model)
        name = filename
        arch = (model.input_dim, model.hidden_dim, model.gnn_output_dim)
        epochs = model.epochs
        rate = model.rate

        # scores 
        auc, cm = scores_gnn(model, valid_set)
        tn, fp, fn, tp = cm.ravel()
        ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

        # result 
        results.append((name, arch, epochs, rate, ba, auc))

    # best model (return) 
    best_model = max(results, key=lambda x: x[4])
    return torch.load(f"folder/models/{best_model[0]}", weights_only=False), results

def test(model, test_set, title='test', threshold=0.5):

    # scores 
    auc, cm = scores_gnn(model, test_set, threshold)
    tn, fp, fn, tp = cm.ravel()
    ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp)) if (tp + fn) > 0 and (tn + fp) > 0 else np.nan

    arch = (model.input_dim, model.hidden_dim, model.gnn_output_dim)

    results = { "title": title,
                "Architecture": arch,
                "TP": int(tp),"FN": int(fn),"TN": int(tn),"FP": int(fp),
                "BA": float(ba),
                "AUC": float(auc)}

    return results

def error_analysis(model, test_set):

    model.eval()
    errors = []

    with torch.no_grad():
        for group, label, data in test_set:

            batch = torch.zeros(data.x.size(0), dtype=torch.long)
            logits = model(data.x, data.edge_index, batch)
            prob = torch.softmax(logits, dim=1)[0, 1].item()
            pred = int(prob >= 0.5)

            if pred != label:
                errors.append((group, label, pred, prob))

    return errors

def best_threshold(model, valid_set):
    model.eval()
    device = next(model.parameters()).device
    y_true, y_prob = [], []

    with torch.no_grad():
        for group, label, data in valid_set:
            data = data.to(device)
            batch = torch.zeros(data.x.size(0), dtype=torch.long, device=device)
            logits = model(data.x, data.edge_index, batch)
            prob = torch.softmax(logits, dim=1)[0, 1].item()
            y_true.append(label)
            y_prob.append(prob)

    thresholds = sorted(set([0.0, 0.5, 1.0] + y_prob))
    return max(
        thresholds,
        key=lambda t: balanced_accuracy_score(
            y_true, [int(p >= t) for p in y_prob]
        )
    )



# features (LR, DT, RF)
# ---------------------------------------------------------
def lr_features(dataset, log_order=False):
    X, y = [], []
    for group, label, data in dataset:
        n = data.num_nodes
        degree = data.edge_index.size(1) / n
        X.append([np.log(n) if log_order else n, degree])
        y.append(label)
    return X, y

# cross-validation 
# ---------------------------------------------------------
def cross_validation(gnn_model, train_set, valid_set):

    dataset = train_set + valid_set
    labels = [label for _, label, _ in dataset]

    arch = (gnn_model.input_dim, gnn_model.hidden_dim, gnn_model.gnn_output_dim)
    epochs = gnn_model.epochs
    rate = gnn_model.rate

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    for fold, (train_idx, valid_idx) in enumerate(skf.split(dataset, labels), 1):

        fold_train = [dataset[i] for i in train_idx]
        fold_valid = [dataset[i] for i in valid_idx]

        model = GroupGCN(*arch)
        train(model, fold_train, epochs, rate)

        auc, cm = scores_gnn(model, fold_valid)
        tn, fp, fn, tp = cm.ravel()
        ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

        results.append((fold, ba, auc))

    # mean
    means = np.mean([row[1:] for row in results], axis=0)

    return results, means

# compare 
# ---------------------------------------------------------
def compare_gnn_lr_dt_rf(gnn_model, lr_model, dt_model, rf_model, test_set):

    # GNN
    gnn_auc, gnn_cm = scores_gnn(gnn_model, test_set)
    tn, fp, fn, tp = gnn_cm.ravel()
    gnn_ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

    # LR
    X_test, y_true = lr_features(test_set, log_order=True)
    y_prob = lr_model.predict_proba(X_test)[:, 1]
    y_pred = lr_model.predict(X_test)
    lr_auc, lr_cm = scores_others(y_true, y_pred, y_prob)
    tn, fp, fn, tp = lr_cm.ravel()
    lr_ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

    # DT
    X_test, y_true = lr_features(test_set)
    y_pred = dt_model.predict(X_test)
    y_prob = dt_model.predict_proba(X_test)[:, 1]
    dt_auc, dt_cm = scores_others(y_true, y_pred, y_prob)
    tn, fp, fn, tp = dt_cm.ravel()
    dt_ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

    # RF
    X_test, y_true = lr_features(test_set)
    y_pred = rf_model.predict(X_test)
    y_prob = rf_model.predict_proba(X_test)[:, 1]
    rf_auc, rf_cm = scores_others(y_true, y_pred, y_prob)
    tn, fp, fn, tp = rf_cm.ravel()
    rf_ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

    # results
    results = []
    for name, auc, ba, cm in [
        ("GNN", gnn_auc, gnn_ba, gnn_cm),
        ("LR",  lr_auc,  lr_ba,  lr_cm),
        ("DT",  dt_auc,  dt_ba,  dt_cm),
        ("RF",  rf_auc,  rf_ba,  rf_cm)
    ]:
        tn, fp, fn, tp = cm.ravel()
        results.append((name, tp, fn, tn, fp, ba, auc))

    return results


# data 
# ---------------------------------------------------------
def data_create(R, feature_type="both",
                input_file="data.csv",
                output_file="data2.pt",
                alt = False):


    ''' data.csv (name,label) --> data2.pt (name,label,graph) '''


    # 1. Load CSV  (data.csv)
    # 2. Construct Cayley graphs
    # 3. Convert graphs to PyTorch Geometric
    # 4. Create & save (data2.pt)
    
    # Load CSV
    # df = pd.read_csv("data.csv", usecols=["group", "solvable"])
    df = pd.read_csv(input_file, usecols=["group", "solvable"])

    def create_groups(group_name, R, alt=False):
        match = re.fullmatch(r"C(\d+)", group_name)
        if match: return Cn_raw_data(int(match.group(1)), R, alt)
        match = re.fullmatch(r"D(\d+)", group_name)
        if match: return Dn_raw_data(int(match.group(1)), R, alt)
        match = re.fullmatch(r"Q(\d+)", group_name)
        if match: return Q_raw_data(int(match.group(1)), R, alt)
        match = re.fullmatch(r"S(\d+)", group_name)
        if match: return Sn_raw_data(int(match.group(1)), R, alt)
        match = re.fullmatch(r"A(\d+)", group_name)
        if match: return An_raw_data(int(match.group(1)), R, alt)
        match = re.fullmatch(r"PSL2_(\d+)", group_name)
        if match: return PSL2p_raw_data(int(match.group(1)), R, alt)
        match = re.fullmatch(r"SL2_(\d+)", group_name)
        if match: return SL2_raw_data(int(match.group(1)), R, alt)
        match = re.fullmatch(r"C(\d+)xC(\d+)", group_name)
        if match: return CnxCm_raw_data(*map(int, match.groups()), R, alt)
        match = re.fullmatch(r"C(\d+)xD(\d+)", group_name)
        if match: return CnXDm_raw_data(*map(int, match.groups()), R, alt)
        match = re.fullmatch(r"C(\d+)xQ(\d+)", group_name)
        if match: return CnXQm_raw_data(*map(int, match.groups()), R, alt)
        match = re.fullmatch(r"C(\d+)xS(\d+)", group_name)
        if match: return CnXSm_raw_data(*map(int, match.groups()), R, alt)
        match = re.fullmatch(r"C(\d+)xA(\d+)", group_name)
        if match: return CnXAm_raw_data(*map(int, match.groups()), R, alt)
        match = re.fullmatch(r"D(\d+)xQ(\d+)", group_name)
        if match: return DnXQm_raw_data(*map(int, match.groups()), R, alt)
        match = re.fullmatch(r"D(\d+)xS(\d+)", group_name)
        if match: return DnXSm_raw_data(*map(int, match.groups()), R, alt)
        match = re.fullmatch(r"D(\d+)xA(\d+)", group_name)
        if match: return DnXAm_raw_data(*map(int, match.groups()), R, alt)
        match = re.fullmatch(r"Q(\d+)xS(\d+)", group_name)
        if match: return QnXSm_raw_data(*map(int, match.groups()), R, alt)
        match = re.fullmatch(r"Q(\d+)xA(\d+)", group_name)
        if match: return QnXAm_raw_data(*map(int, match.groups()), R, alt)
        raise ValueError(f"Unknown group: {group_name}")

    # Convert to PyTorch Geometric
    def to_pyg(nodes, edges, distances):
        num_nodes = len(nodes)

        degrees = torch.zeros(num_nodes, 1)
        for u, v in edges:
            degrees[u] += 1

        distance_values = [distances[node] for node in nodes]
        distance_features = torch.tensor(distance_values, dtype=torch.float).view(num_nodes, 1)

        # x = torch.cat([degrees, distance_features], dim=1)
        if feature_type == "both":
            x = torch.cat([degrees, distance_features], dim=1)
        elif feature_type == "degree":
            x = degrees
        elif feature_type == "distance":
            x = distance_features
        elif feature_type == "constant":
            x = torch.ones(num_nodes, 1)
        else:
            raise ValueError(f"Unknown feature type: {feature_type}")

        edge_index = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous()

        return Data(x=x, edge_index=edge_index)


    # data2.pt (create)
    data2 = []
    for row in df.itertuples(index=False):
        nodes, edges, distances = create_groups(row.group, R, alt)   # nodes & edges 
        graph = to_pyg(nodes, edges, distances)            
        label = int(row.solvable)                               # label     
        data2.append((row.group, label, graph))                 # (name, label, graph)
    
    # torch.save(data2, "data2.pt")
    torch.save(data2, output_file)

def data_split(para_split, file):

    data2 = torch.load(file, weights_only=False)                     # data
    train_ratio, valid_ratio, test_ratio = para_split["ratios"]      # ratios 
    seed = para_split["seed"]                                        # seed 
    reserved_family = para_split.get("reserved_family", "")          # reserved family (to test)  

    
    if reserved_family:

        # reserved family (strict/weak)
        # pattern = rf"(?:^|x){re.escape(reserved_family)}\d+(?:x|$)"  # TODO : changed 
        pattern = rf"(?:^|x){re.escape(reserved_family)}_?\d+(?:x|$)"
        reserved = [row for row in data2 if re.search(pattern, row[0])]
        remaining = [row for row in data2 if not re.search(pattern, row[0])]

        # Complete test set to the required size
        test_size = round(len(data2) * test_ratio) - len(reserved)
        labels = [label for _, label, _ in remaining]
        remaining, additional_test = train_test_split(remaining,test_size=test_size,random_state=seed,stratify=labels)

        test_set = reserved + additional_test

        # Split remaining data into train and validation
        labels = [label for _, label, _ in remaining]
        train_set, valid_set = train_test_split(
            remaining,
            test_size=valid_ratio / (train_ratio + valid_ratio),
            random_state=seed,
            stratify=labels
        )

    else:

        # Original splitting
        labels = [label for _, label, _ in data2]
        train_set, temp_set = train_test_split(
            data2, test_size=1-train_ratio,
            random_state=seed, stratify=labels
        )

        temp_labels = [label for _, label, _ in temp_set]
        valid_set, test_set = train_test_split(
            temp_set,
            train_size=valid_ratio/(1-train_ratio),
            random_state=seed,
            stratify=temp_labels
        )

    return train_set, valid_set, test_set

def data_split_iso_groups(para_split, file):

    ''' Splits the data into train/validation/test
        while keeping isomorphic groups together in the same split
        and forcing the entire reserved family into the test set. '''

    ISO_CLASSES = [
        ["C4", "Q4"],
        ["C12", "C3xC4"],
        ["D6", "C2xD3", "C2xS3"],
        ["C14", "C2xC7"],
        ["C15", "C3xC5"],
        ["C18", "C2xC9"],
        ["C20", "C4xC5"],
        ["D10", "C2xD5"],
        ["C21", "C3xC7"],
        ["C24", "C3xC8"],
        ["C2xD6", "D2xS3"],
        ["D15", "C3xD5"],
        ["D21", "C3xD7"],
        ["A5", "PSL2_5"]
    ]

    data2 = torch.load(file, weights_only=False)

    train_ratio, valid_ratio, test_ratio = para_split["ratios"]
    seed = para_split["seed"]
    reserved_family = para_split.get("reserved_family", "")

    # Map each identified isomorphism class to one representative
    iso_map = {}
    for cls in ISO_CLASSES:
        for name in cls:
            iso_map[name] = cls[0]

    # Build indivisible groups of dataset rows
    groups = {}
    for row in data2:
        name = row[0]
        key = iso_map.get(name, name)
        groups.setdefault(key, []).append(row)

    blocks = list(groups.values())

    def flatten(block_list):
        return [row for block in block_list for row in block]

    def split_blocks(block_list, target_count, rng):

        """ Select whole blocks, approximating target_count rows. """

        shuffled = list(block_list)
        rng.shuffle(shuffled)

        selected = []
        remaining = []
        count = 0

        for block in shuffled:
            if abs(count + len(block) - target_count) < abs(count - target_count):
                selected.append(block)
                count += len(block)
            else:
                remaining.append(block)

        return remaining, selected

    rng = np.random.default_rng(seed)

    if reserved_family:

        pattern   = rf"(?:^|x){re.escape(reserved_family)}\d+(?:x|$)"
        reserved  = []
        remaining = []

        for block in blocks:
            if any(re.search(pattern, row[0]) for row in block):
                reserved.append(block)
            else:
                remaining.append(block)

        target_test = round(len(data2) * test_ratio)
        additional_size = max(0, target_test - len(flatten(reserved)))

        remaining, additional_test = split_blocks(remaining, additional_size, rng)
        test_set = flatten(reserved + additional_test)

        target_valid = round(len(data2) * valid_ratio)
        remaining, validation = split_blocks(remaining, target_valid, rng)

        train_set = flatten(remaining)
        valid_set = flatten(validation)

    else:

        target_test = round(len(data2) * test_ratio)
        remaining, test_blocks = split_blocks(blocks, target_test, rng)

        target_valid = round(len(data2) * valid_ratio)
        remaining, valid_blocks = split_blocks(remaining, target_valid, rng)

        train_set = flatten(remaining)
        valid_set = flatten(valid_blocks)
        test_set  = flatten(test_blocks)

    # Check that identified isomorphic groups do not cross splits
    membership = {}

    for split_name, dataset in [
        ("train", train_set),
        ("validation", valid_set),
        ("test", test_set)
    ]:
        for row in dataset:
            name = row[0]
            key = iso_map.get(name, name)

            if key in membership:
                assert membership[key] == split_name, f"Isomorphic leakage: {name}"

            membership[key] = split_name

    print(f"Train: {len(train_set)}, Validation: {len(valid_set)}, Test: {len(test_set)}")

    return train_set, valid_set, test_set



# scores 
# ---------------------------------------------------------
def scores_gnn(model, dataset, threshold=0.5):

    # model, dataset --> (y_true, y_pred, y_prob)
    def predictions():
        y_true, y_pred, y_prob = [], [], []
        model.eval()
        device = next(model.parameters()).device
        with torch.no_grad():
            for group, label, data in dataset:
                data = data.to(device)
                batch = torch.zeros(data.x.size(0), dtype=torch.long, device=device)
                logits = model(data.x, data.edge_index, batch)
                prob = torch.softmax(logits, dim=1)[0, 1].item()
                y_true.append(label)
                y_pred.append(int(prob >= threshold))
                y_prob.append(prob)
        return y_true, y_pred, y_prob

    # (y_true, y_pred, y_prob) --> scores
    y_true, y_pred, y_prob = predictions()
    # auc = roc_auc_score(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob) if len(set(y_true)) == 2 else np.nan
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return auc, cm

def scores_others(y_true, y_pred, y_prob):
    auc = roc_auc_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return auc, cm

def confidence_interval(mean, std, n=40):
    margin = t.ppf(0.975, n-1) * std / np.sqrt(n)
    return mean - margin, mean + margin


# save & print & erase & create 
# ---------------------------------------------------------
def save_split(train_set, valid_set, test_set):

    sets = [("Train", train_set), ("Valid", valid_set), ("Test", test_set)]
    total = sum(len(s) for _, s in sets)

    results = []

    for name, dataset in sets + [("Total", train_set + valid_set + test_set)]:
        n = len(dataset)
        p = sum(label == 1 for _, label, _ in dataset)
        q = n - p

        results.append((name, p, q, n, 100*p/n, 100*q/n, 100*n/total))

    return results

def save_families_dist(train_set, valid_set, test_set):

    families = {
        "A": "Alternating groups",
        "C": "Cyclic groups",
        "D": "Dihedral groups",
        "Q": "Quaternion groups",
        "S": "Symmetric groups",
        "PSL2": "Projective special linear groups",
        "SL2": "Special linear groups",
        "Products": "Direct product groups"
    }

    def family(group):
        if "x" in group:
            return "Products"
        if group.startswith("PSL2"):
            return "PSL2"
        if group.startswith("SL2"):
            return "SL2"
        return group[0]

    def count(dataset, key):
        return sum(family(group) == key for group, _, _ in dataset)

    results = []

    for key, name in families.items():
        a = count(train_set, key)
        b = count(valid_set, key)
        c = count(test_set, key)

        results.append((name, a, b, c, a+b+c))

    # total
    a = len(train_set)
    b = len(valid_set)
    c = len(test_set)

    results.append(("Total", a, b, c, a+b+c))

    return results

def save_spliting_content(train_set, valid_set, test_set):

    results = []

    for name, dataset in [
        ("Train", train_set),
        ("Validation", valid_set),
        ("Test", test_set)
    ]:
        groups = ", ".join(row[0] for row in dataset)
        results.append((name, groups))

    return results

def erase_models(): 
    shutil.rmtree("models", ignore_errors=True)
    os.makedirs("models", exist_ok=True)
    
def create_folder():
    os.makedirs("folder/exps", exist_ok=True)
    index = [int(d[4:]) for d in os.listdir("folder/exps")
             if d.startswith("exp-") and d[4:].isdigit()]
    exp_index = max(index, default=0) + 1
    folder = f"folder/exps/exp-{exp_index}"
    os.makedirs(folder)
    return folder



# referee 
# ---------------------------------------------------------
def plot_learning_curves(model, train_set, valid_set, epochs, rate):

    # para
    xlabel      = "Epoch"
    ylabel      = "Loss"
    label0      = "Train"
    label1      = "Validation"
    legend_size = 17 
    xlabel_size = 17
    ylabel_size = 17
    xticks_size = 13
    yticks_size = 13
    figsize     = (8, 6)

    # loss & optimizer
    device = next(model.parameters()).device

    n0 = sum(label == 0 for _, label, _ in train_set)
    n1 = sum(label == 1 for _, label, _ in train_set)
    weights = torch.tensor([len(train_set)/(2*n0), len(train_set)/(2*n1)],dtype=torch.float, device=device)
    loss_func = torch.nn.CrossEntropyLoss(weight=weights, reduction="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    train_losses, valid_losses = [], []

    # training & validation
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for _, label, data in train_set:
            data = data.to(device)
            batch = torch.zeros(data.x.size(0), dtype=torch.long, device=device)
            target = torch.tensor([label], dtype=torch.long, device=device)
            optimizer.zero_grad()
            logits = model(data.x, data.edge_index, batch)
            loss = loss_func(logits, target)
            loss.backward()
            optimizer.step()
            total += loss.item()
        train_losses.append(total / len(train_set))
        model.eval()
        total = 0.0
        with torch.no_grad():
            for _, label, data in valid_set:
                data = data.to(device)
                batch = torch.zeros(data.x.size(0), dtype=torch.long, device=device)
                target = torch.tensor([label], dtype=torch.long, device=device)
                logits = model(data.x, data.edge_index, batch)
                total += loss_func(logits, target).item()
        valid_losses.append(total / len(valid_set))

    # plot
    plt.figure(figsize=figsize)
    plt.plot(range(1, epochs+1), train_losses, label=label0)
    plt.plot(range(1, epochs+1), valid_losses, label=label1)
    plt.xlabel(xlabel, fontsize=xlabel_size)
    plt.ylabel(ylabel, fontsize=ylabel_size)
    plt.xticks(fontsize=xticks_size)
    plt.yticks(fontsize=yticks_size)
    plt.legend(fontsize=legend_size)
    plt.tight_layout()
    plt.savefig(Path.home() / "Desktop" / "plot_learning_curves.png", dpi=300)
    plt.close()

    return train_losses, valid_losses

def plot_roc_gnn(model, test_set):

    # para
    xlabel      = "False Positive Rate"
    ylabel      = "True Positive Rate"
    legend_size = 17
    xlabel_size = 17
    ylabel_size = 17
    xticks_size = 13
    yticks_size = 13
    figsize     = (8, 6)

    # compute predicted probabilities
    y_true, y_score = [], []
    model.eval()
    device = next(model.parameters()).device

    with torch.no_grad():
        for _, label, data in test_set:
            data = data.to(device)
            batch = torch.zeros(data.x.size(0), dtype=torch.long, device=device)
            logits = model(data.x, data.edge_index, batch)
            probability = torch.softmax(logits, dim=1)[0, 1].item()
            y_true.append(label)
            y_score.append(probability)

    # compute ROC and AUC
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    # plot
    plt.figure(figsize=figsize)
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel(xlabel, fontsize=xlabel_size)
    plt.ylabel(ylabel, fontsize=ylabel_size)
    plt.xticks(fontsize=xticks_size)
    plt.yticks(fontsize=yticks_size)
    plt.legend(fontsize=legend_size)
    plt.tight_layout()
    plt.savefig(Path.home() / "Desktop" / "plot_roc_gnn.png", dpi=300)
    plt.close()

def plot_score_distributions(model, test_set):
    
    # para 
    xlabel      = "Predicted Probability of Solvability"
    ylabel      = "Number of Groups"
    label0      = "Non-solvable"
    label1      = "Solvable"
    legend_size = 17
    xlabel_size = 17
    ylabel_size = 17
    xticks_size = 13
    yticks_size = 13
    figsize     = (8, 6)
    bins        = 20
    alpha       = 0.6

    # compute predicted probabilities
    y_true, y_score = [], []
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        for _, label, data in test_set:
            data = data.to(device)
            batch = torch.zeros(data.x.size(0), dtype=torch.long, device=device)
            logits = model(data.x, data.edge_index, batch)
            probability = torch.softmax(logits, dim=1)[0, 1].item()
            y_true.append(label)
            y_score.append(probability)
    y_true = np.array(y_true)
    y_score = np.array(y_score)

    # plot 
    plt.figure(figsize=figsize)
    plt.hist(y_score[y_true == 0], bins=bins, alpha=alpha, label=label0)
    plt.hist(y_score[y_true == 1], bins=bins, alpha=alpha, label=label1)
    plt.xlabel(xlabel, fontsize=xlabel_size)
    plt.ylabel(ylabel, fontsize=ylabel_size)
    plt.xticks(fontsize=xticks_size)
    plt.yticks(fontsize=yticks_size)
    plt.legend(fontsize=legend_size)
    plt.tight_layout()
    plt.savefig(Path.home() / "Desktop" / "plot_score_distributions.png", dpi=300)
    plt.close()

def train_early_stopping(model, train_set, valid_set,
                         epochs=50, rate=0.005, patience=5):
    import copy

    device = next(model.parameters()).device
    n0 = sum(label == 0 for _, label, _ in train_set)
    n1 = sum(label == 1 for _, label, _ in train_set)

    weights = torch.tensor(
        [len(train_set)/(2*n0), len(train_set)/(2*n1)],
        dtype=torch.float, device=device
    )

    loss_func = torch.nn.CrossEntropyLoss(weight=weights, reduction="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()

        for _, label, data in train_set:
            data = data.to(device)
            batch = torch.zeros(data.x.size(0), dtype=torch.long, device=device)
            target = torch.tensor([label], dtype=torch.long, device=device)

            optimizer.zero_grad()
            logits = model(data.x, data.edge_index, batch)
            loss = loss_func(logits, target)
            loss.backward()
            optimizer.step()

        model.eval()
        valid_loss = 0.0

        with torch.no_grad():
            for _, label, data in valid_set:
                data = data.to(device)
                batch = torch.zeros(data.x.size(0), dtype=torch.long, device=device)
                target = torch.tensor([label], dtype=torch.long, device=device)
                logits = model(data.x, data.edge_index, batch)
                valid_loss += loss_func(logits, target).item()

        valid_loss /= len(valid_set)

        if valid_loss < best_loss:
            best_loss = valid_loss
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            break

    model.load_state_dict(best_state)

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_loss:.4f}")

    return model

def degree_family_analysis(data_P0, data_P1):

    d0 = torch.load(data_P0, weights_only=False)
    d1 = torch.load(data_P1, weights_only=False)

    assert [(g, y) for g, y, _ in d0] == [(g, y) for g, y, _ in d1]

    def score(dataset):

        families, degrees = [], []

        for group, label, data in dataset:

            family = re.sub(r"\d+", "", group)
            degree = data.edge_index.size(1) / data.num_nodes

            families.append(family)
            degrees.append(str(degree))

        return normalized_mutual_info_score(families, degrees)

    nmi_P0 = score(d0)
    nmi_P1 = score(d1)

    results = []

    for seed in range(40):

        rng = random.Random(seed)
        mixed = [rng.choice([g0, g1]) for g0, g1 in zip(d0, d1)]
        results.append(score(mixed))

    mean = np.mean(results)
    std  = np.std(results, ddof=1)

    return nmi_P0, nmi_P1, mean, std

def data_split_iso_groups(para_split, file):

    ''' splits the data into train/validation/test 
        while keeping isomorphic groups together in the same split 
        and forcing the entire reserved family into the test set.'''

    ISO_CLASSES = [
            ["C4", "Q4"],
            ["C12", "C3xC4"],
            ["D6", "C2xD3", "C2xS3"],
            ["C14", "C2xC7"],
            ["C15", "C3xC5"],
            ["C18", "C2xC9"],
            ["C20", "C4xC5"],
            ["D10", "C2xD5"],
            ["C21", "C3xC7"],
            ["C24", "C3xC8"],
            ["C2xD6", "D2xS3"],
            ["D15", "C3xD5"],
            ["D21", "C3xD7"],
            ["A5", "PSL2_5"]
        ]
    

    data2 = torch.load(file, weights_only=False)

    train_ratio, valid_ratio, test_ratio = para_split["ratios"]
    seed = para_split["seed"]
    reserved_family = para_split.get("reserved_family", "")

    # Map each identified isomorphism class to one representative
    iso_map = {}
    for cls in ISO_CLASSES:
        for name in cls: iso_map[name] = cls[0]

    # Build indivisible groups of dataset rows
    groups = {}
    for row in data2:
        name = row[0]
        key = iso_map.get(name, name)
        groups.setdefault(key, []).append(row)

    blocks = list(groups.values())

    def flatten(block_list): return [row for block in block_list for row in block]

    def split_blocks(block_list, target_count, rng):
        
        """ Select whole blocks, approximating target_count rows. """
        
        shuffled = list(block_list)
        rng.shuffle(shuffled)

        selected = []
        remaining = []
        count = 0

        for block in shuffled:
            if abs(count + len(block) - target_count) < abs(count - target_count):
                selected.append(block)
                count += len(block)
            else: remaining.append(block)
        return remaining, selected

    rng = np.random.default_rng(seed)

    if reserved_family:

        pattern     = rf"(?:^|x){re.escape(reserved_family)}_?\d+(?:x|$)"
        reserved    = []
        remaining   = []
        for block in blocks:
            if any(re.search(pattern, row[0]) for row in block): reserved.append(block)
            else: remaining.append(block)

        assert reserved, f"No groups found for {reserved_family}"
        target_test = round(len(data2) * test_ratio)
        additional_size = max(0, target_test - len(flatten(reserved)) )
        remaining, additional_test = split_blocks(remaining, additional_size, rng)
        test_set = flatten(reserved + additional_test)
        target_valid = round(len(data2) * valid_ratio)
        remaining, validation = split_blocks(remaining, target_valid, rng)
        train_set = flatten(remaining)
        valid_set = flatten(validation)
    else:
        target_test = round(len(data2) * test_ratio)
        remaining, test_blocks = split_blocks(blocks, target_test, rng)
        target_valid = round(len(data2) * valid_ratio)
        remaining, valid_blocks = split_blocks(remaining, target_valid, rng)
        train_set = flatten(remaining)
        valid_set = flatten(valid_blocks)
        test_set = flatten(test_blocks)

    # Check that identified isomorphic groups do not cross splits
    membership = {}
    for split_name, dataset in [("train", train_set),("validation", valid_set),("test", test_set)]:
        for row in dataset:
            name = row[0]
            key = iso_map.get(name, name)
            if key in membership: assert membership[key] == split_name, (f"Isomorphic leakage: {name}")
            membership[key] = split_name

    print(f"Train: {len(train_set)}, Validation: {len(valid_set)}, Test: {len(test_set)}")

    return train_set, valid_set, test_set

class GroupFeatures:

        # features 
        # ---------------------------------------------
        @staticmethod
        def normalized_growth_series(data):
            return torch.bincount(data.x[:, 1].long()).float() / data.num_nodes      # both 
            # return torch.bincount(data.x[:, -1].long()).float() / data.num_nodes   # distance 

        @staticmethod
        def group_order(data):
            return data.num_nodes

        @staticmethod
        def average_degree(data):
            return data.edge_index.size(1) / data.num_nodes

        @staticmethod
        def mean_distance(data):
            return data.x[:, 1].float().mean().item()     # both 
            # return data.x[:, -1].float().mean().item()  # distance 

        @staticmethod
        def diameter(data):
            return int(data.x[:, 1].max().item())    # both 
            # return int(data.x[:, -1].max().item()) # distance 

        # extract 
        # ---------------------------------------------
        @staticmethod
        def extract(data, max_diameter):

            growth = GroupFeatures.normalized_growth_series(data).tolist()
            growth += [0.0] * (max_diameter + 1 - len(growth))

            order = GroupFeatures.group_order(data)
            degree = GroupFeatures.average_degree(data)
            distance = GroupFeatures.mean_distance(data)
            diameter = GroupFeatures.diameter(data)

            return growth + [order, degree, distance, diameter]

        @staticmethod
        def extract_dataset(dataset, max_diameter):

            X, y = [], []

            for group, label, data in dataset:

                X.append(GroupFeatures.extract(data, max_diameter))
                y.append(int(label))

            return np.array(X), np.array(y)

        @staticmethod
        def max_diameter(datasets):

            return max(
                GroupFeatures.diameter(data)
                for dataset in datasets
                for group, label, data in dataset
            )

def C2_clean(data):
    # Simple undirected Cayley graph; remove duplicate edges and loops.
    edges = {(int(u), int(v)) for u, v in data.edge_index.T.tolist() if u != v}
    edges |= {(v, u) for u, v in edges}
    edge_index = torch.tensor(sorted(edges), dtype=torch.long).T.contiguous()
    degree = torch.bincount(edge_index[0], minlength=data.num_nodes).float()
    assert torch.all(degree == degree[0]), 'Non-regular graph: check original construction/radius'
    return Data(x=torch.stack([degree, data.x[:, 1].float()], dim=1), edge_index=edge_index)

def C2_key(data):
    return (data.num_nodes, int(data.x[0, 0]), int(data.x[:, 1].max()))

def C2_base(order, kind, degree, diameter, seed=17, trials=12000):
    # Solvable H: cyclic or dihedral; search symmetric generating sets.
    from itertools import combinations
    rng = random.Random(seed)
    m = order if kind == 'C' else order // 2
    elements = [(a, b) for a in range(m) for b in range(1 if kind == 'C' else 2)]
    identity = (0, 0)
    def mul(u, v):
        return ((u[0] + (-1)**u[1] * v[0]) % m, (u[1] + v[1]) % 2)
    def inv(u):
        return ((-(-1)**u[1] * u[0]) % m, u[1])
    singles = [u for u in elements if u != identity and inv(u) == u]
    pairs = [u for u in elements if u != identity and u < inv(u)]
    seen = set()
    for _ in range(trials):
        # Enumerate possible involution/inverse-pair counts by random sampling.
        choices = [k for k in range(degree + 1) if k <= len(singles) and (degree-k)%2 == 0 and (degree-k)//2 <= len(pairs)]
        if not choices: return None
        k = rng.choice(choices)
        gens = rng.sample(singles, k)
        for u in rng.sample(pairs, (degree-k)//2): gens.extend([u, inv(u)])
        key = tuple(sorted(gens))
        if key in seen: continue
        seen.add(key)
        distances = {identity: 0}
        queue = deque([identity])
        while queue:
            u = queue.popleft()
            for g in gens:
                v = mul(u, g)
                if v not in distances:
                    distances[v] = distances[u] + 1
                    queue.append(v)
        if len(distances) != order or max(distances.values()) != diameter: continue
        nodes = sorted(distances)
        index = {u:i for i,u in enumerate(nodes)}
        edges = [(index[u], index[mul(u,g)]) for u in nodes for g in gens]
        return nodes, edges, distances, key
    return None

def C2_product(n, base):
    nodes, edges, distances, gens = base
    h = len(nodes)
    cyclic = sorted({1 % n, (-1) % n} - {0})
    product_edges = [(i*h+u, i*h+v) for i in range(n) for u,v in edges]
    product_edges += [(i*h+u, ((i+s)%n)*h+u) for i in range(n) for u in range(h) for s in cyclic]
    edge_index = torch.tensor(product_edges, dtype=torch.long).T.contiguous()
    degree = torch.bincount(edge_index[0], minlength=n*h).float()
    distance = torch.tensor([min(i,n-i)+distances[u] for i in range(n) for u in nodes], dtype=torch.float)
    return Data(x=torch.stack([degree,distance],dim=1), edge_index=edge_index)



# TODO : get originals !!! 
# ------------------------------------
def C2_create_matched(dataset):

    pairs = []
    cache = {}
    targets = [r for r in dataset if r[1]==0 and re.fullmatch(r'C\d+x(?:A5|A6|S5)',r[0])]

    for name,label,data in targets:
        n = int(name.split('x')[0][1:])
        order,degree,diameter = C2_key(data)
        h = order//n
        assert order == n*{'A5':60,'A6':360,'S5':120}[name.split('x')[1]]
        k = degree - len({1%n,(-1)%n}-{0})
        d = diameter - n//2
        key = (h,k,d)

        if key not in cache:
            cache[key] = None
            for kind in ['C','D']:
                base = C2_base(h,kind,k,d)
                if base is not None:
                    cache[key] = (kind,base)
                    break

        if cache[key] is None:
            continue

        kind,base = cache[key]
        control = C2_product(n,base)
        assert C2_key(control)==C2_key(data)
        control_name = f'C{n}x{kind}{h if kind=="C" else h//2}'
        pairs.append(((name,0,data),(control_name,1,control)))

    return pairs, cache

def C2_features(rows, max_d, enhanced=False, log_order=False):

    X,y = [],[]

    for _,label,data in rows:
        order,degree,diam = C2_key(data)
        row = [np.log(order) if log_order else order,degree]

        if enhanced:
            p = np.bincount(data.x[:,1].long().cpu().numpy(),minlength=max_d+1)/order
            row += [float(data.x[:,1].mean()),diam]+p[:max_d+1].tolist()+[p[max_d+1:].sum()]

        X.append(row)
        y.append(label)

    return np.array(X),np.array(y)



# single-seed (pipelines) 
# ---------------------------------------------------------
if (0): # data : create 
    data_create(R=2000, 
                feature_type = "both",
                input_file   = "data.csv",
                output_file  = "data2.pt",
                alt = False)
    

    # ablation 
    # data_create(R=1000, feature_type="degree")
    # data_create(R=1000, feature_type="distance")
    # data_create(R=1000, feature_type="constant")

if (0): # single-seed : test


    # para
    family      = 'A'
    seed        = 17
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}

    folder      = create_folder()
    filename    = f"{folder}/txt-test-results.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data2.pt"

    # data : create
    if True:  
        print('data (create)')
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)
        train_set, valid_set, test_set = data_split(para_split, data_output)

    # models (erase)
    shutil.rmtree("folder/models", ignore_errors=True)
    os.makedirs("folder/models", exist_ok=True)

    # model & arch
    model_type  = GroupGCN
    dim_input   = 2 # train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    # train | valid | test | error analysis
    train_models(experiments, train_set, seed=3, model_type=model_type)
    gnn_model, results_valid = valid(valid_set)
    results_test  = test(gnn_model, test_set, "Combined")
    results_error = error_analysis(gnn_model, test_set)

    # save results
    with open(filename, "w") as f:

        # para
        f.write(f"family       = {family}\n")
        f.write(f"seed_split   = {seed}\n")
        f.write(f"seed_weights = 3\n")
        f.write(f"experiments  = {experiments}\n")

        # validation
        f.write("\n\nVALID\n")
        f.write("-" * 30 + "\n")
        f.write(f"{'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")
        for name, arch, epochs, rate, ba, auc in results_valid:
            f.write(f"{name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test
        r = results_test
        f.write(f"\n\n{r['title']}\n")
        f.write("-" * 30 + "\n")
        f.write(f"{'Architecture':<18}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")
        f.write(f"{str(r['Architecture']):<18}, {r['TP']:<8}, {r['FN']:<8}, {r['TN']:<8}, {r['FP']:<8}, {r['BA']:<8.4f}, {r['AUC']:<8.4f}\n")

        # error analysis
        f.write("\n\nERROR ANALYSIS\n")
        f.write("-" * 55 + "\n")
        f.write(f"{'Group':<18}, {'True':<8}, {'Pred':<8}, {'Prob':<10}\n")
        for group, label, pred, prob in results_error:
            f.write(f"{group:<18}, {label:<8}, {pred:<8}, {prob:<10.4f}\n")

if (0): # single-seed : baseline-models

    # para
    family      = 'A'
    seed        = 17
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}

    folder      = create_folder()
    filename    = f"{folder}/txt-baseline-comparison.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)
        train_set, valid_set, test_set = data_split(para_split, data_output)

    # models (erase)
    shutil.rmtree("folder/models", ignore_errors=True)
    os.makedirs("folder/models", exist_ok=True)

    # model & arch
    model_type  = GroupGCN
    dim_input   = train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    # GNN
    train_models(experiments, train_set, seed=3, model_type=model_type)
    gnn_model, results_valid = valid(valid_set)

    # LR
    X_train_lr, y_train = lr_features(train_set, log_order=True)
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train_lr, y_train)

    # DT and RF: original features
    X_train, y_train = lr_features(train_set)

    # DT
    dt_model = DecisionTreeClassifier(max_depth=3, random_state=0)
    dt_model.fit(X_train, y_train)

    # RF
    rf_model = RandomForestClassifier(n_estimators=100, random_state=0)
    rf_model.fit(X_train, y_train)

    # comparison
    results_test = compare_gnn_lr_dt_rf(gnn_model, lr_model, dt_model, rf_model, test_set)

    # save results
    with open(filename, "w") as f:

        # para
        f.write(f"family       = {family}\n")
        f.write(f"seed_split   = {seed}\n")
        f.write(f"seed_weights = 3\n")
        f.write(f"experiments  = {experiments}\n")

        # validation
        f.write("\n\nVALID\n")
        f.write("-" * 30 + "\n")
        f.write(f"{'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")
        for name, arch, epochs, rate, ba, auc in results_valid:
            f.write(f"{name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test
        f.write("\n\nGNN vs LR vs DT vs RF (Test)\n")
        f.write("-" * 75 + "\n")
        f.write(f"{'Model':<12}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")
        for name, tp, fn, tn, fp, ba, auc in results_test:
            f.write(f"{name:<12}, {tp:<8}, {fn:<8}, {tn:<8}, {fp:<8}, {ba:<8.4f}, {auc:<8.4f}\n")

if (0): # single-seed : cross-validation

    # para
    family      = 'A'
    seed        = 17
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}

    folder      = create_folder()
    filename    = f"{folder}/txt-cross-validation.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)
        train_set, valid_set, test_set = data_split(para_split, data_output)

    # models (erase)
    shutil.rmtree("folder/models", ignore_errors=True)
    os.makedirs("folder/models", exist_ok=True)

    # model & arch
    model_type  = GroupGCN
    dim_input   = train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    # train | valid | cross-validation
    train_models(experiments, train_set, seed=3, model_type=model_type)
    gnn_model, results_valid = valid(valid_set)
    results_cv, means = cross_validation(gnn_model, train_set, valid_set)

    # save results
    with open(filename, "w") as f:

        # para
        f.write(f"family       = {family}\n")
        f.write(f"seed_split   = {seed}\n")
        f.write(f"seed_weights = 3\n")
        f.write(f"experiments  = {experiments}\n")

        # validation
        f.write("\n\nVALID\n")
        f.write("-" * 30 + "\n")
        f.write(f"{'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")
        for name, arch, epochs, rate, ba, auc in results_valid:
            f.write(f"{name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # cross-validation
        f.write("\n\nCROSS-VALIDATION (5 folds)\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'Fold':<8}, {'BA':<12}, {'AUC':<12}\n")

        for fold, ba, auc in results_cv:
            f.write(f"{fold:<8}, {ba:<12.4f}, {auc:<12.4f}\n")

        f.write("-" * 35 + "\n")
        f.write(f"{'Mean':<8}, {means[0]:<12.4f}, {means[1]:<12.4f}\n")

if (0): # single-seed : reserved/non-reserved test-set

    # para
    family      = 'S'
    seed        = 17
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}

    folder      = create_folder()
    filename    = f"{folder}/txt-reserved-non-reserved.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)
        train_set, valid_set, test_set = data_split(para_split, data_output)

    # test-set (reserved & non-reserved)
    test_reserved = [item for item in test_set if any(re.fullmatch(rf"{family}\d+", part) for part in item[0].split("x"))]
    test_non_reserved = [item for item in test_set if not any(re.fullmatch(rf"{family}\d+", part) for part in item[0].split("x"))]

    # models (erase)
    shutil.rmtree("folder/models", ignore_errors=True)
    os.makedirs("folder/models", exist_ok=True)

    # model & arch
    model_type  = GroupGCN
    dim_input   = train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    # train | valid
    train_models(experiments, train_set, seed=3, model_type=model_type)
    gnn_model, results_valid = valid(valid_set)

    # test
    R1 = test(gnn_model, test_set,          "Combined")
    R2 = test(gnn_model, test_reserved,     f"{family}-reserved")
    R3 = test(gnn_model, test_non_reserved, "Non-reserved")

    # save results
    with open(filename, "w") as f:

        # para
        f.write(f"family       = {family}\n")
        f.write(f"seed_split   = {seed}\n")
        f.write(f"seed_weights = 3\n")
        f.write(f"experiments  = {experiments}\n")

        # validation
        f.write("\n\nVALID\n")
        f.write("-" * 30 + "\n")
        f.write(f"{'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")
        for name, arch, epochs, rate, ba, auc in results_valid:
            f.write(f"{name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test
        f.write("\n\nTEST (Reserved / Non-reserved)\n")
        f.write("-" * 75 + "\n")
        f.write(f"{'Title':<18}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")
        for R in (R1, R2, R3):
            f.write(f"{R['title']:<18}, {R['TP']:<8}, {R['FN']:<8}, {R['TN']:<8}, {R['FP']:<8}, {R['BA']:<8.4f}, {R['AUC']:<8.4f}\n")

if (0): # single-seed : best-threshold

    # para
    family      = 'S'
    seed        = 17
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}

    folder      = create_folder()
    filename    = f"{folder}/txt-best-threshold.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)
        train_set, valid_set, test_set = data_split(para_split, data_output)

    # models (erase)
    shutil.rmtree("folder/models", ignore_errors=True)
    os.makedirs("folder/models", exist_ok=True)

    # model & arch
    model_type  = GroupGCN
    dim_input   = train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    # train | valid
    train_models(experiments, train_set, seed=3, model_type=model_type)
    gnn_model, results_valid = valid(valid_set)

    # best threshold
    threshold = best_threshold(gnn_model, test_set)

    # test
    results_test = test(gnn_model, test_set, "Combined", threshold)

    # save results
    with open(filename, "w") as f:

        # para
        f.write(f"family       = {family}\n")
        f.write(f"seed_split   = {seed}\n")
        f.write(f"seed_weights = 3\n")
        f.write(f"experiments  = {experiments}\n")
        f.write(f"threshold    = {threshold:.4f}\n")

        # validation
        f.write("\n\nVALID\n")
        f.write("-" * 30 + "\n")
        f.write(f"{'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")
        for name, arch, epochs, rate, ba, auc in results_valid:
            f.write(f"{name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test
        r = results_test
        f.write(f"\n\n{r['title']}\n")
        f.write("-" * 75 + "\n")
        f.write(f"{'Architecture':<18}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")
        f.write(f"{str(r['Architecture']):<18}, {r['TP']:<8}, {r['FN']:<8}, {r['TN']:<8}, {r['FP']:<8}, {r['BA']:<8.4f}, {r['AUC']:<8.4f}\n")

if (0): # single-seed : splitting-data

    # para
    family      = 'A'
    seed        = 17
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}

    folder      = create_folder()
    filename    = f"{folder}/txt-splitting-data.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)
        train_set, valid_set, test_set = data_split(para_split, data_output)

    # results
    results_split    = save_split(train_set, valid_set, test_set)
    results_families = save_families_dist(train_set, valid_set, test_set)
    results_content  = save_spliting_content(train_set, valid_set, test_set)

    # save results
    with open(filename, "w") as f:

        # para
        f.write(f"family       = {family}\n")
        f.write(f"seed_split   = {seed}\n")

        # data distribution
        f.write("\n\nDATA DISTRIBUTION\n")
        f.write("-" * 75 + "\n")
        f.write(f"{'Split':<10}, {'Positive':<18}, {'Negative':<18}, {'Total':<18}\n")

        for name, p, q, n, pct_p, pct_q, pct_n in results_split:
            f.write(f"{name:<10}, {f'{p} ({pct_p:.1f}%)':<18}, {f'{q} ({pct_q:.1f}%)':<18}, {f'{n} ({pct_n:.1f}%)':<18}\n")

        # family distribution
        f.write("\n\nFAMILY DISTRIBUTION\n")
        f.write("-" * 85 + "\n")
        f.write(f"{'Family':<36}, {'Train':<10}, {'Valid':<10}, {'Test':<10}, {'Total':<10}\n")

        for name, a, b, c, total in results_families:
            f.write(f"{name:<36}, {a:<10}, {b:<10}, {c:<10}, {total:<10}\n")

        # splitting content
        f.write("\n\nSPLITTING CONTENT\n")

        for name, groups in results_content:
            f.write(f"\n{name}\n")
            f.write("-" * 40 + "\n")
            f.write(textwrap.fill(groups, width=100, break_long_words=False) + "\n\n")

if (0): # single-seed : ablation : feature-vector

    # para
    family      = 'A'
    seed        = 17
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
    features    = ["both", "distance", "degree", "constant"]

    folder      = create_folder()
    data_input  = "data.csv"
    filename    = f"{folder}/txt-ablation-feature-vector.txt"

    results = []

    for feature in features:
        print(f"\nfeature = {feature}")
        data_output = f"{folder}/data-{feature}.pt"

        # data : create
        if True:
            print("data (create)")
            data_create(R=1000, feature_type=feature, input_file=data_input, output_file=data_output, alt=False)
            train_set, valid_set, test_set = data_split(para_split, data_output)

        # models (erase)
        shutil.rmtree("folder/models", ignore_errors=True)
        os.makedirs("folder/models", exist_ok=True)

        # model & arch
        model_type  = GroupGCN
        dim_input   = train_set[0][2].x.shape[1]
        experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

        # train | valid | test
        train_models(experiments, train_set, seed=3, model_type=model_type)
        gnn_model, results_valid = valid(valid_set)
        results_test = test(gnn_model, test_set, "Combined")

        results.append((feature, experiments, results_valid, results_test))

    # save results
    with open(filename, "w") as f:

        # para
        f.write(f"family       = {family}\n")
        f.write(f"seed_split   = {seed}\n")
        f.write(f"seed_weights = 3\n")
        f.write(f"features     = {features}\n")
        f.write(f"R            = 1000\n")

        # validation
        for feature, experiments, results_valid, results_test in results:

            f.write(f"\n\nVALID ({feature})\n")
            f.write(f"experiments = {experiments}\n")
            f.write("-" * 30 + "\n")
            f.write(f"{'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

            for name, arch, epochs, rate, ba, auc in results_valid:
                f.write(f"{name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test
        f.write("\n\nTEST (Feature-vector ablation)\n")
        f.write("-" * 75 + "\n")
        f.write(f"{'Feature':<12}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for feature, experiments, results_valid, R in results:
            f.write(f"{feature:<12}, {R['TP']:<8}, {R['FN']:<8}, {R['TN']:<8}, {R['FP']:<8}, {R['BA']:<8.4f}, {R['AUC']:<8.4f}\n")

if (0): # single-seed : ablation : Direct-Product percentage

    ''' Referee 2 — Comment 1 (Page 5). '''

    # para
    families    = ['S', 'A']
    percentages = [1.00] # [0.5, 0.75, 1.00]
    seed        = 17
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]

    folder      = create_folder()
    file_output = f"{folder}/txt-ablation-direct-products.txt"
    data_input  = "data.csv"

    results = []

    for family in families:
        for percentage in percentages:

            print(f"family = {family}, percentage = {percentage}")

            para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
            data_csv    = f"{folder}/data-{family}-{percentage:.2f}.csv"
            data_output = f"{folder}/data-{family}-{percentage:.2f}.pt"

            # data : create
            if True:
                print("data (create)")

                # data (upload)
                with open(data_input, newline="") as f:
                    reader = csv.DictReader(f)
                    fields = reader.fieldnames
                    data = list(reader)

                dp    = [row for row in data if "x" in row["group"]]
                other = [row for row in data if "x" not in row["group"]]

                random.seed(17)
                direct_products = random.sample(dp, int(len(dp) * percentage))
                selected = {row["group"] for row in direct_products}

                data_new = [row for row in data if "x" not in row["group"] or row["group"] in selected]

                with open(data_csv, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(data_new)

                # data.csv --> data.pt
                data_create(R=1000, input_file=data_csv, output_file=data_output)

                # split
                train_set, valid_set, test_set = data_split(para_split, data_output)

            # models (erase)
            shutil.rmtree("folder/models", ignore_errors=True)
            os.makedirs("folder/models", exist_ok=True)

            # model & arch
            model_type = GroupGCN

            # train | valid | test
            train_models(experiments, train_set, seed=3, model_type=model_type)
            gnn_model, results_valid = valid(valid_set)
            results_test = test(gnn_model, test_set, "Combined")

            # error analysis : misclassified direct products
            results_error = []

            gnn_model.eval()
            device = next(gnn_model.parameters()).device

            with torch.no_grad():
                for group, label, data in test_set:
                    if "x" not in group:
                        continue

                    data = data.to(device)
                    batch = torch.zeros(data.x.size(0), dtype=torch.long, device=device)
                    logits = gnn_model(data.x, data.edge_index, batch)
                    prob = torch.softmax(logits, dim=1)[0, 1].item()
                    pred = int(prob >= 0.5)

                    if pred != int(label):
                        results_error.append((group, label, pred, prob))

            # variables (add)
            n_train       = len(train_set)
            n_valid       = len(valid_set)
            n_test        = len(test_set)
            dp_proportion = len(direct_products) / len(data_new)

            results.append((family, percentage, n_train, n_valid, n_test,
                            dp_proportion, results_valid, results_test, results_error))

    # save results
    with open(file_output, "w") as f:

        # para
        f.write(f"families     = {families}\n")
        f.write(f"percentages  = {percentages}\n")
        f.write(f"seed_split   = {seed}\n")
        f.write(f"seed_weights = 3\n")
        f.write(f"experiments  = {experiments}\n")
        f.write(f"R            = 1000\n")
        f.write("Ablation     = Direct-Product percentage\n")

        # validation
        for family, p, tr, va, te, dp, results_valid, r, errors in results:

            f.write(f"\n\nVALID ({family}, {p:.2f})\n")
            f.write("-" * 30 + "\n")
            f.write(f"{'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

            for name, arch, epochs, rate, ba, auc in results_valid:
                f.write(f"{name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test
        f.write("\n\nTEST (Direct-Product percentage)\n")

        headers = ["Family", "DP retained", "Train", "Valid", "Test",
                   "DP proportion", "TP", "FN", "TN", "FP", "BA", "AUC"]

        widths = [6, 11, 5, 5, 5, 13, 3, 3, 3, 3, 6, 6]

        header_line = ", ".join(f"{h:<{w}}" for h, w in zip(headers, widths))

        f.write(header_line + "\n")
        f.write("-" * len(header_line) + "\n")

        for family, p, tr, va, te, dp, results_valid, r, errors in results:

            values = [family, f"{p:.2f}", tr, va, te, f"{dp:.4f}",
                      r["TP"], r["FN"], r["TN"], r["FP"],
                      f'{r["BA"]:.4f}', f'{r["AUC"]:.4f}']

            f.write(", ".join(f"{str(v):<{w}}" for v, w in zip(values, widths)) + "\n")

        # error analysis
        for family, p, tr, va, te, dp, results_valid, r, errors in results:

            f.write(f"\n\nMISCLASSIFIED DIRECT PRODUCTS ({family}, {p:.2f})\n")
            f.write("-" * 55 + "\n")
            f.write(f"{'Group':<18}, {'True':<8}, {'Pred':<8}, {'Prob':<10}\n")

            for group, label, pred, prob in errors:
                f.write(f"{group:<18}, {label:<8}, {pred:<8}, {prob:<10.4f}\n")

if (0): # single-seed : ablation : GNN-type, num-layers, pooling-method

    ''' A single-seed experiment (seed 17)
        testing diff configurations (GNN-type, num-of-layers, pooling-method) '''

    # para
    families    = ['S', 'A']
    seed        = 17

    experiments = [("GCN", 1, "mean"), ("GCN", 1, "max"), ("GCN", 1, "sum"),
                   ("GCN", 2, "mean"), ("GCN", 2, "max"), ("GCN", 2, "sum"),
                   ("GCN", 3, "mean"), ("GCN", 3, "max"), ("GCN", 3, "sum"),

                   ("GIN", 1, "mean"), ("GIN", 1, "max"), ("GIN", 1, "sum"),
                   ("GIN", 2, "mean"), ("GIN", 2, "max"), ("GIN", 2, "sum"),
                   ("GIN", 3, "mean"), ("GIN", 3, "max"), ("GIN", 3, "sum"),

                   ("SAGE", 1, "mean"), ("SAGE", 1, "max"), ("SAGE", 1, "sum"),
                   ("SAGE", 2, "mean"), ("SAGE", 2, "max"), ("SAGE", 2, "sum"),
                   ("SAGE", 3, "mean"), ("SAGE", 3, "max"), ("SAGE", 3, "sum")]
                

    folder      = create_folder()
    file_output = f"{folder}/txt-ablation-architecture.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    results = []
    for family in families:

        # data : split
        para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
        train_set, valid_set, test_set = data_split(para_split, data_output)

        for arch, layers, pooling in experiments:

            print(f"\n{family},{arch},{layers},{pooling}")
            set_seed(seed)

            # models (erase)
            shutil.rmtree("folder/models", ignore_errors=True)
            os.makedirs("folder/models", exist_ok=True)

            # model & arch
            dim_input = train_set[0][2].x.shape[1]
            model = GroupGCN_Ablation(dim_input=dim_input,
                                      dim_hidden=32,
                                      dim_output=32,
                                      num_layers=layers,
                                      pooling=pooling,
                                      architecture=arch)

            # train | test
            model = train(model, train_set, epochs=10, rate=0.005)

            result = test(model, test_set,
                          title=f"{family} | {arch} | {layers} layers | {pooling}",
                          threshold=0.5)

            results.append(result)

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Ablation : GNN-type, num-layers, pooling-method\n")
        f.write(f"families     = {families}\n")
        f.write(f"seed_split   = {seed}\n")
        f.write(f"seed_weights = {seed}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write("epochs       = 10\n")
        f.write("rate         = 0.005\n")
        f.write("threshold    = 0.5\n")

        # test
        f.write("\n\nTEST (Architecture ablation)\n")
        f.write("-" * 90 + "\n")
        f.write(f"{'Family':<8}, {'Model':<8}, {'Layers':<8}, {'Pooling':<8}, {'TP':<6}, {'FN':<6}, {'TN':<6}, {'FP':<6}, {'BA':<8}, {'AUC':<8}\n")

        for r in results:
            family, arch, layers, pooling = r["title"].split(" | ")
            layers = layers.split()[0]

            f.write(f"{family:<8}, {arch:<8}, {layers:<8}, {pooling:<8}, "
                    f"{r['TP']:<6}, {r['FN']:<6}, {r['TN']:<6}, {r['FP']:<6}, "
                    f"{r['BA']:<8.4f}, {r['AUC']:<8.4f}\n")

if (0): # single-seed : order >= 60 : reserved-family

    # para
    family      = 'S'
    seed        = 17
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}

    folder      = create_folder()
    file_output = f"{folder}/txt-order-60.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)
        train_set, valid_set, test_set = data_split(para_split, data_output)

    # models (erase)
    shutil.rmtree("folder/models", ignore_errors=True)
    os.makedirs("folder/models", exist_ok=True)

    # model & arch
    model_type  = GroupGCN
    dim_input   = train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    # train | valid
    train_models(experiments, train_set, seed=3, model_type=model_type)
    gnn_model, results_valid = valid(valid_set)

    # test-set : order >= 60
    test_60 = [(group, label, data) for group, label, data in test_set if data.num_nodes >= 60]

    n_solvable     = sum(int(label) == 1 for _, label, _ in test_60)
    n_non_solvable = sum(int(label) == 0 for _, label, _ in test_60)
    n_total        = len(test_60)

    # test
    results_test = test(gnn_model, test_60, f"{family}-reserved, order >= 60")

    # save results
    with open(file_output, "w") as f:

        # para
        f.write(f"family       = {family}\n")
        f.write(f"seed_split   = {seed}\n")
        f.write(f"seed_weights = 3\n")
        f.write(f"experiments  = {experiments}\n")
        f.write("Protocol     = 0\n")

        # validation
        f.write("\n\nVALID\n")
        f.write("-" * 30 + "\n")
        f.write(f"{'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for name, arch, epochs, rate, ba, auc in results_valid:
            f.write(f"{name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test-set statistics
        f.write("\n\nTEST-SET (Order >= 60)\n")
        f.write("-" * 30 + "\n")
        f.write(f"Solvable     = {n_solvable}\n")
        f.write(f"Non-solvable = {n_non_solvable}\n")
        f.write(f"Total        = {n_total}\n")

        # test
        r = results_test
        f.write(f"\n\n{r['title']}\n")
        f.write("-" * 75 + "\n")
        f.write(f"{'Architecture':<18}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")
        f.write(f"{str(r['Architecture']):<18}, {r['TP']:<8}, {r['FN']:<8}, {r['TN']:<8}, {r['FP']:<8}, {r['BA']:<8.4f}, {r['AUC']:<8.4f}\n")

if (0): # single-seed : controlled-evaluation : Isomorphism-Controlled Dataset Splitting

    ''' Identified isomorphic groups are kept in the same split
        (Train, Validation or Test). '''

    # para
    family      = 'A'
    seed        = 17
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}

    folder      = create_folder()
    file_output = f"{folder}/txt-isomorphism-controlled.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)
        train_set, valid_set, test_set = data_split_iso_groups(para_split, data_output)

    # data : statistics
    results_split = save_split(train_set, valid_set, test_set)

    # data : verification
    splits = {"Train": {row[0] for row in train_set},
              "Validation": {row[0] for row in valid_set},
              "Test": {row[0] for row in test_set}}

    # Verify reserved-family groups
    pattern = rf"(?:^|x){re.escape(family)}\d+(?:x|$)"

    for split_name in ["Train", "Validation"]:
        assert not any(re.search(pattern, g) for g in splits[split_name]), f"Reserved group found in {split_name}"

    print("PASS: No identified isomorphic leakage.")
    print("PASS: All reserved-family groups are in Test.")

    # models (erase)
    shutil.rmtree("folder/models", ignore_errors=True)
    os.makedirs("folder/models", exist_ok=True)

    # model & arch
    model_type  = GroupGCN
    dim_input   = train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    # train | valid | test
    train_models(experiments, train_set, seed=3, model_type=model_type)
    gnn_model, results_valid = valid(valid_set)
    results_test = test(gnn_model, test_set, "Combined")

    # save results
    with open(file_output, "w") as f:

        # para
        f.write(f"family       = {family}\n")
        f.write(f"seed_split   = {seed}\n")
        f.write(f"seed_weights = 3\n")
        f.write(f"experiments  = {experiments}\n")

        # data distribution
        f.write("\n\nDATA DISTRIBUTION\n")
        f.write("-" * 75 + "\n")
        f.write(f"{'Split':<10}, {'Positive':<18}, {'Negative':<18}, {'Total':<18}\n")

        for name, p, q, n, pct_p, pct_q, pct_n in results_split:
            f.write(f"{name:<10}, {f'{p} ({pct_p:.1f}%)':<18}, {f'{q} ({pct_q:.1f}%)':<18}, {f'{n} ({pct_n:.1f}%)':<18}\n")

        # verification
        f.write("\n\nDATA VERIFICATION\n")
        f.write("-" * 55 + "\n")
        f.write("PASS: No identified isomorphic leakage.\n")
        f.write("PASS: All reserved-family groups are in Test.\n")

        # validation
        f.write("\n\nVALID\n")
        f.write("-" * 30 + "\n")
        f.write(f"{'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for name, arch, epochs, rate, ba, auc in results_valid:
            f.write(f"{name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test
        r = results_test

        f.write(f"\n\n{r['title']}\n")
        f.write("-" * 75 + "\n")
        f.write(f"{'Architecture':<18}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")
        f.write(f"{str(r['Architecture']):<18}, {r['TP']:<8}, {r['FN']:<8}, {r['TN']:<8}, {r['FP']:<8}, {r['BA']:<8.4f}, {r['AUC']:<8.4f}\n")

if (0): # single-seed : LR (new)

    # para
    family      = 'A'
    seed        = 17
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}

    folder      = create_folder()
    file_output = f"{folder}/txt-baseline-comparison-LR-new.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)
        train_set, valid_set, test_set = data_split(para_split, data_output)

    # models (erase)
    shutil.rmtree("folder/models", ignore_errors=True)
    os.makedirs("folder/models", exist_ok=True)

    # model & arch
    model_type  = GroupGCN
    dim_input   = train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    # GNN
    train_models(experiments, train_set, seed=3, model_type=model_type)
    gnn_model, results_valid = valid(valid_set)

    # LR, DT, RF : original features
    X_train, y_train = lr_features(train_set)

    # LR
    lr_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    lr_model.fit(X_train, y_train)

    # DT
    dt_model = DecisionTreeClassifier(max_depth=3, random_state=0)
    dt_model.fit(X_train, y_train)

    # RF
    rf_model = RandomForestClassifier(n_estimators=100, random_state=0)
    rf_model.fit(X_train, y_train)

    # comparison
    results_test = []

    # GNN
    r = test(gnn_model, test_set, "GNN")
    results_test.append(("GNN", r["TP"], r["FN"], r["TN"], r["FP"], r["BA"], r["AUC"]))

    # LR, DT, RF
    X_test, y_true = lr_features(test_set)

    for name, model in [("LR", lr_model), ("DT", dt_model), ("RF", rf_model)]:

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        auc, cm = scores_others(y_true, y_pred, y_prob)
        tn, fp, fn, tp = cm.ravel()
        ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

        results_test.append((name, tp, fn, tn, fp, ba, auc))

    # save results
    with open(file_output, "w") as f:

        # para
        f.write(f"family       = {family}\n")
        f.write(f"seed_split   = {seed}\n")
        f.write(f"seed_weights = 3\n")
        f.write(f"experiments  = {experiments}\n")
        f.write("LR           = StandardScaler + LogisticRegression\n")

        # validation
        f.write("\n\nVALID\n")
        f.write("-" * 30 + "\n")
        f.write(f"{'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for name, arch, epochs, rate, ba, auc in results_valid:
            f.write(f"{name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test
        f.write("\n\nGNN vs LR vs DT vs RF (Test)\n")
        f.write("-" * 75 + "\n")
        f.write(f"{'Model':<12}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for name, tp, fn, tn, fp, ba, auc in results_test:
            f.write(f"{name:<12}, {tp:<8}, {fn:<8}, {tn:<8}, {fp:<8}, {ba:<8.4f}, {auc:<8.4f}\n")

if (0): # single-seed : Training & Diagnostic Analysis : 3 plots

    # para
    family      = 'A'
    seed        = 17
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}

    folder      = create_folder()
    file_output = f"{folder}/txt-training-diagnostic.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)
        train_set, valid_set, test_set = data_split(para_split, data_output)

    # models (erase)
    shutil.rmtree("folder/models", ignore_errors=True)
    os.makedirs("folder/models", exist_ok=True)

    # model & arch
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]

    # GNN : original
    train_models(experiments, train_set, seed=3, model_type=model_type)
    gnn_model, results_valid = valid(valid_set)
    results_original = test(gnn_model, test_set, "Original")

    # GNN : early stopping
    set_seed(3)
    model_es = GroupGCN(2, 32, 32)
    model_es = train_early_stopping(model_es, train_set, valid_set,
                                    epochs=50, rate=0.005, patience=5)
    results_es = test(model_es, test_set, "Early stopping")

    # learning curves model
    set_seed(3)
    model = GroupGCN(2, 32, 32)

    # plots
    plot_roc_gnn(gnn_model, test_set)
    plot_learning_curves(model, train_set, valid_set, epochs=20, rate=0.005)
    plot_score_distributions(gnn_model, test_set)

    # save results
    with open(file_output, "w") as f:

        # para
        f.write(f"family       = {family}\n")
        f.write(f"seed_split   = {seed}\n")
        f.write(f"seed_weights = 3\n")
        f.write(f"experiments  = {experiments}\n")
        f.write("Early stopping : epochs=50, rate=0.005, patience=5\n")
        f.write("Learning curves: epochs=20, rate=0.005\n")

        # validation
        f.write("\n\nVALID\n")
        f.write("-" * 30 + "\n")
        f.write(f"{'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for name, arch, epochs, rate, ba, auc in results_valid:
            f.write(f"{name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test
        f.write("\n\nTEST (Original vs Early stopping)\n")
        f.write("-" * 90 + "\n")
        f.write(f"{'Method':<18}, {'Architecture':<18}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in [results_original, results_es]:
            f.write(f"{r['title']:<18}, {str(r['Architecture']):<18}, "
                    f"{r['TP']:<8}, {r['FN']:<8}, {r['TN']:<8}, {r['FP']:<8}, "
                    f"{r['BA']:<8.4f}, {r['AUC']:<8.4f}\n")




# multi-seed (pipelines) 
# ---------------------------------------------------------
if (0): # multi-seed : Hyperpar-Sensitivity-Analysis (hidden-dim, learning-rate, epochs)

    ''' 5 seeds | Original split | S/A-reserved | GCN
        Hyperparameter sensitivity | BA/AUC | Mean ± STD '''

    # para
    seeds    = [17,18]  #  [17, 18, 19, 20, 21]
    families = ['S']    #  ['S', 'A']

    experiments = [
        ("GCN", 16, 0.001, 5), ("GCN", 16, 0.001, 10), ("GCN", 16, 0.001, 20),
        # ("GCN", 16, 0.005, 5), ("GCN", 16, 0.005, 10), ("GCN", 16, 0.005, 20),
        # ("GCN", 16, 0.01,  5), ("GCN", 16, 0.01,  10), ("GCN", 16, 0.01,  20),

        # ("GCN", 32, 0.001, 5), ("GCN", 32, 0.001, 10), ("GCN", 32, 0.001, 20),
        # ("GCN", 32, 0.005, 5), ("GCN", 32, 0.005, 10), ("GCN", 32, 0.005, 20),
        # ("GCN", 32, 0.01,  5), ("GCN", 32, 0.01,  10), ("GCN", 32, 0.01,  20),

        # ("GCN", 64, 0.001, 5), ("GCN", 64, 0.001, 10), ("GCN", 64, 0.001, 20),
        # ("GCN", 64, 0.005, 5), ("GCN", 64, 0.005, 10), ("GCN", 64, 0.005, 20),
        # ("GCN", 64, 0.01,  5), ("GCN", 64, 0.01,  10), ("GCN", 64, 0.01,  20),
    ]

    folder      = create_folder()
    file_output = f"{folder}/txt-hyperparameter-sensitivity.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    results = []
    for family in families:
        for seed in seeds:

            set_seed(seed)

            # data : split
            para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
            train_set, valid_set, test_set = data_split(para_split, data_output)

            for arch, dim, rate, epochs in experiments:

                print(f"\n{family},{seed},{arch},{dim},{rate},{epochs}")
                set_seed(seed)

                # models (erase)
                shutil.rmtree("folder/models", ignore_errors=True)
                os.makedirs("folder/models", exist_ok=True)

                # model & arch
                model = GroupGCN(dim_input=2, dim_hidden=dim, dim_output=32)

                # train | test
                model = train(model, train_set, epochs=epochs, rate=rate)
                result = test(model, test_set,
                              title=f"{family} | {arch} | {dim} | {rate}",
                              threshold=0.5)

                # results (add)
                result.update({
                    "Family": family,
                    "Seed": seed,
                    "arch": arch,
                    "Hidden dim": dim,
                    "Learning rate": rate,
                    "Epochs": epochs
                })

                results.append(result)

    # summary
    summary = []
    for family in families:
        for arch, dim, rate, epochs in experiments:

            values = [
                r for r in results
                if r["Family"] == family
                and r["arch"] == arch
                and r["Hidden dim"] == dim
                and r["Learning rate"] == rate
                and r["Epochs"] == epochs
            ]

            BA_mean  = np.mean([r["BA"] for r in values])
            BA_std   = np.std([r["BA"] for r in values], ddof=1)
            AUC_mean = np.mean([r["AUC"] for r in values])
            AUC_std  = np.std([r["AUC"] for r in values], ddof=1)

            summary.append({
                "Family": family,
                "arch": arch,
                "dim": dim,
                "rate": rate,
                "epochs": epochs,
                "BA_mean": BA_mean,
                "BA_std": BA_std,
                "AUC_mean": AUC_mean,
                "AUC_std": AUC_std
            })

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Hyperparameter-Sensitivity-Analysis\n")
        f.write(f"families     = {families}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write("seed_weights = seed_split\n")
        f.write("dim_output   = 32\n")
        f.write("threshold    = 0.5\n")
        f.write("R            = 2000\n")

        # test : individual seeds
        f.write("\n\nTEST (Individual seeds)\n")
        f.write("-" * 110 + "\n")
        f.write(f"{'Family':<8}, {'Seed':<6}, {'Model':<8}, "
                f"{'Hidden dim':<12}, {'Rate':<8}, {'Epochs':<8}, "
                f"{'TP':<5}, {'FN':<5}, {'TN':<5}, {'FP':<5}, "
                f"{'BA':<8}, {'AUC':<8}\n")

        for r in results:

            f.write(f"{r['Family']:<8}, {r['Seed']:<6}, {r['arch']:<8}, "
                    f"{r['Hidden dim']:<12}, {r['Learning rate']:<8}, {r['Epochs']:<8}, "
                    f"{r['TP']:<5}, {r['FN']:<5}, {r['TN']:<5}, {r['FP']:<5}, "
                    f"{r['BA']:<8.4f}, {r['AUC']:<8.4f}\n")

        # summary : mean & std
        f.write("\n\nSUMMARY (Mean +- STD)\n")
        f.write("-" * 106 + "\n")

        f.write(f"{'Family':<8}, {'Model':<8}, {'Hidden dim':<12}, "
                f"{'Learning rate':<15}, {'Epochs':<8}, "
                f"{'BA (mean +- std)':<22}, {'AUC (mean +- std)':<22}\n")

        for r in summary:

            ba  = f"{r['BA_mean']:.4f} +- {r['BA_std']:.4f}"
            auc = f"{r['AUC_mean']:.4f} +- {r['AUC_std']:.4f}"

            f.write(f"{r['Family']:<8}, {r['arch']:<8}, {r['dim']:<12}, "
                    f"{r['rate']:<15}, {r['epochs']:<8}, "
                    f"{ba:<22}, {auc:<22}\n")

if (0): # multi-seed : Original split : GCN vs LR/DT/RF : Combined/Reserved/Non-reserved : Tables 7 & 8

    ''' EXP-1 : 40 seeds | Original split | GCN vs LR/DT/RF | BA/AUC | Mean ± STD
        EXP-2 : 40 seeds | Original split | GNN | Combined/Reserved/Non-reserved | BA/AUC | Mean ± STD
    '''

    # para
    model_type      = GroupGCN
    experiments     = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    #seedsGNN        = list(range(40))
    seedsGNN        = list(range(2))
    reserved_family = "PSL2"  # S | A | SL2_ | PSL2_ | D

    folder      = create_folder()
    file_output = f"{folder}/txt-multi-seed-comparison.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    # results
    results              = []
    results_combined     = []
    results_reserved     = []
    results_non_reserved = []
    results_individual   = []
    misclassified_groups = Counter()

    # metrics
    def get_metrics(auc, cm):

        tn, fp, fn, tp = cm.ravel()

        recall_solvable     = tp / (tp + fn) if (tp + fn) else np.nan
        recall_non_solvable = tn / (tn + fp) if (tn + fp) else np.nan
        ba = 0.5 * (recall_solvable + recall_non_solvable)

        return [ba, auc, tn, fp, fn, tp, recall_solvable, recall_non_solvable]

    def predict_reserved_groups(model, dataset, threshold=0.5):

        model.eval()
        device = next(model.parameters()).device
        errors = []

        with torch.no_grad():
            for group, label, data in dataset:

                if label != 0:
                    continue

                data = data.to(device)
                batch = torch.zeros(data.x.size(0), dtype=torch.long, device=device)
                logits = model(data.x, data.edge_index, batch)
                prob = torch.softmax(logits, dim=1)[0, 1].item()

                if prob >= threshold:
                    errors.append(group)

        return errors

    # 40 seeds
    for seed in seedsGNN:

        print(f"\nSeed: {seed}")

        # data : split
        para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": reserved_family}
        train_set, valid_set, test_set = data_split(para_split, data_output)

        # reserved & non-reserved subsets
        test_reserved     = [item for item in test_set if any(re.fullmatch(rf"{reserved_family}\d+", part) for part in item[0].split("x"))]
        test_non_reserved = [item for item in test_set if not any(re.fullmatch(rf"{reserved_family}\d+", part) for part in item[0].split("x"))]

        # models (erase)
        shutil.rmtree("folder/models", ignore_errors=True)
        os.makedirs("folder/models", exist_ok=True)

        # GNN
        train_models(experiments, train_set, seed=seed, model_type=model_type)
        gnn_model, results_valid = valid(valid_set)

        # LR, DT, RF
        X_train, y_train = lr_features(train_set)

        # LR
        lr_model = LogisticRegression(max_iter=1000)
        lr_model.fit(X_train, y_train)

        # DT
        dt_model = DecisionTreeClassifier(max_depth=3, random_state=0)
        dt_model.fit(X_train, y_train)

        # RF
        rf_model = RandomForestClassifier(n_estimators=100, random_state=0)
        rf_model.fit(X_train, y_train)

        # Table 7 : BA and AUC
        results_test = compare_gnn_lr_dt_rf(gnn_model, lr_model, dt_model, rf_model, test_set)

        scores = {row[0]: row for row in results_test}

        gnn_ba, gnn_auc = scores["GNN"][5:7]
        lr_ba, lr_auc   = scores["LR"][5:7]
        dt_ba, dt_auc   = scores["DT"][5:7]
        rf_ba, rf_auc   = scores["RF"][5:7]

        results.append([gnn_ba, lr_ba, dt_ba, rf_ba, gnn_auc, lr_auc, dt_auc, rf_auc])

        # Table 8 : reserved
        auc_r, cm_r = scores_gnn(gnn_model, test_reserved)
        metrics_reserved = get_metrics(auc_r, cm_r)
        results_reserved.append(metrics_reserved)

        # misclassified groups
        errors = predict_reserved_groups(gnn_model, test_reserved)
        misclassified_groups.update(errors)

        assert len(errors) == int(cm_r.ravel()[1])

        # Table 8 : non-reserved
        auc_n, cm_n = scores_gnn(gnn_model, test_non_reserved)
        metrics_non_reserved = get_metrics(auc_n, cm_n)
        results_non_reserved.append(metrics_non_reserved)

        # Table 8 : combined
        cm_c = cm_r + cm_n
        combined = get_metrics(gnn_auc, cm_c)
        combined[0] = gnn_ba
        results_combined.append(combined)

        # results : individual seed
        results_individual.append({
            "Seed": seed,
            "Valid": results_valid,
            "Test": results_test,
            "Combined": combined,
            "Reserved": metrics_reserved,
            "Non-reserved": metrics_non_reserved,
            "Errors": errors
        })

        print(f"GNN BA: {gnn_ba:.4f}")

    # convert to arrays
    results              = np.array(results)
    results_combined     = np.array(results_combined)
    results_reserved     = np.array(results_reserved)
    results_non_reserved = np.array(results_non_reserved)

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ             = Multi-seed baseline comparison\n")
        f.write(f"reserved_family = {reserved_family}\n")
        f.write(f"seeds           = {seedsGNN}\n")
        f.write(f"experiments     = {experiments}\n")
        f.write("seed_weights    = seed_split\n")
        f.write("R               = 2000\n")

        # validation : individual seeds
        f.write("\n\nVALID (Individual seeds)\n")
        f.write("-" * 90 + "\n")
        f.write(f"{'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test : individual seeds
        f.write("\n\nTEST (Individual seeds : GNN vs LR vs DT vs RF)\n")
        f.write("-" * 85 + "\n")
        f.write(f"{'Seed':<6}, {'Model':<12}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            for name, tp, fn, tn, fp, ba, auc in r["Test"]:
                f.write(f"{r['Seed']:<6}, {name:<12}, {tp:<8}, {fn:<8}, {tn:<8}, {fp:<8}, {ba:<8.4f}, {auc:<8.4f}\n")

        # test : combined / reserved / non-reserved
        f.write("\n\nTEST (Individual seeds : Combined/Reserved/Non-reserved)\n")
        f.write("-" * 110 + "\n")
        f.write(f"{'Seed':<6}, {'Subset':<16}, {'TP':<6}, {'FN':<6}, {'TN':<6}, {'FP':<6}, {'BA':<8}, {'AUC':<8}, {'Solvable recall':<18}, {'Non-solvable recall':<20}\n")

        for r in results_individual:
            for subset in ["Combined", "Reserved", "Non-reserved"]:

                ba, auc, tn, fp, fn, tp, recall_s, recall_ns = r[subset]

                f.write(f"{r['Seed']:<6}, {subset:<16}, {tp:<6}, {fn:<6}, {tn:<6}, {fp:<6}, {ba:<8.4f}, {auc:<8.4f}, {recall_s:<18.4f}, {recall_ns:<20.4f}\n")

        # Table 7
        f.write(f"\n\nTable 7: Multi-seed performance ({reserved_family}-reserved)\n")
        f.write("-" * 120 + "\n")

        columns = ["Statistic", "GNN BA", "LR BA", "DT BA", "RF BA", "GNN AUC", "LR AUC", "DT AUC", "RF AUC"]

        f.write(", ".join(f"{c:>12}" for c in columns) + "\n")

        for name, row in [("Mean", results.mean(axis=0)), ("Std", results.std(axis=0))]:
            f.write(f"{name:>12}, " + ", ".join(f"{x:>12.4f}" for x in row) + "\n")

        # Table 8
        f.write(f"\n\nTable 8: Multi-seed GNN performance ({reserved_family}-reserved)\n")
        f.write("-" * 100 + "\n")

        metrics = ["BA", "AUC", "TN", "FP", "FN", "TP", "Solvable recall", "Non-solvable recall"]

        f.write(f"{'Metric':<24}, {'Combined':>22}, {'Reserved':>22}, {'Non-reserved':>22}\n")

        for j, metric in enumerate(metrics):

            row = []

            for arr in [results_combined, results_reserved, results_non_reserved]:

                v = arr[:, j]

                if np.all(np.isnan(v)):
                    row.append("N/A")
                else:
                    mean = np.nanmean(v)
                    std  = np.nanstd(v)
                    row.append(f"{mean:.4f} +- {std:.4f}")

            f.write(f"{metric:<24}, " + ", ".join(f"{x:>22}" for x in row) + "\n")

        # misclassified groups
        f.write("\n\nMISCLASSIFIED NON-SOLVABLE RESERVED GROUPS\n")
        f.write("-" * 65 + "\n")
        f.write(f"{'Group':<35}, {'Errors':>10}, {'Frequency':>12}\n")

        for group, count in misclassified_groups.most_common():
            f.write(f"{group:<35}, {count:>10}, {count / len(seedsGNN):>12.4f}\n")

        if not misclassified_groups:
            f.write("None\n")

if (0): # multi-seed : Original split : Statistical-Significance + Model-comparison (baselines): Table 9

    ''' Model-Comparison (Table 7)         : 40 seeds | Original splits | GCN vs LR/DT/RF | BA, AUC | Mean, STD
        Statistical-Significance (Table 9) : 40 seeds | Original splits | GCN vs LR/DT/RF | BA | t-test | Mean-difference | 95% CI | Holm-adjusted p-values '''

    # para
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    # seeds       = list(range(40))
    seeds       = list(range(2))
    family      = "PSL2"

    folder      = create_folder()
    file_output = f"{folder}/txt-statistical-significance.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    results = []
    results_individual = []

    # experiments
    for seed in seeds:

        print(f"\nSeed: {seed}")

        # data : split
        para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
        train_set, valid_set, test_set = data_split(para_split, data_output)

        # models (erase)
        shutil.rmtree("folder/models", ignore_errors=True)
        os.makedirs("folder/models", exist_ok=True)

        # GNN
        train_models(experiments, train_set, seed=seed, model_type=model_type)
        gnn_model, results_valid = valid(valid_set)

        # LR : logarithmic order
        X_train_lr, y_train = lr_features(train_set, log_order=True)
        lr_model = LogisticRegression(max_iter=1000)
        lr_model.fit(X_train_lr, y_train)

        # DT and RF : original features
        X_train, y_train = lr_features(train_set)

        # DT
        dt_model = DecisionTreeClassifier(max_depth=3, random_state=0)
        dt_model.fit(X_train, y_train)

        # RF
        rf_model = RandomForestClassifier(n_estimators=100, random_state=0)
        rf_model.fit(X_train, y_train)

        # comparison
        results_test = compare_gnn_lr_dt_rf(gnn_model, lr_model, dt_model, rf_model, test_set)

        scores = {row[0]: row for row in results_test}

        gnn_ba, gnn_auc = scores["GNN"][5:7]
        lr_ba, lr_auc   = scores["LR"][5:7]
        dt_ba, dt_auc   = scores["DT"][5:7]
        rf_ba, rf_auc   = scores["RF"][5:7]

        results.append([gnn_ba, lr_ba, dt_ba, rf_ba])

        results_individual.append({
            "Seed"  : seed,
            "Valid" : results_valid,
            "Test"  : results_test
        })

    # parameters
    results    = np.array(results)
    baselines  = ["LR", "DT", "RF"]
    n          = len(seeds)
    df         = n - 1
    correction = np.sqrt(1 / n + 0.30 / 0.70)
    t_critical = t.ppf(0.975, df)
    summary    = []
    p_values   = []

    # corrected resampled t-test
    for i, baseline in enumerate(baselines, start=1):

        differences = results[:, 0] - results[:, i]
        mean        = np.mean(differences)
        std         = np.std(differences, ddof=1)
        se          = std * correction
        t_stat      = mean / se
        p_value     = t.sf(t_stat, df)
        ci_low      = mean - t_critical * se
        ci_high     = mean + t_critical * se

        p_values.append(p_value)

        summary.append({
            "Baseline" : baseline,
            "Mean"     : mean,
            "CI_low"   : ci_low,
            "CI_high"  : ci_high
        })

    # Holm adjustment
    p_adjusted = multipletests(p_values, method="holm")[1]

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Corrected Statistical Significance\n")
        f.write(f"family       = {family}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")
        f.write(f"correction   = {correction:.4f}\n")
        f.write(f"df           = {df}\n")
        f.write("Test         = One-sided corrected resampled t-test\n")
        f.write("Adjustment   = Holm\n")

        # validation : individual seeds
        f.write("\n\nVALID (Individual seeds)\n")
        f.write("-" * 90 + "\n")
        f.write(f"{'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test : individual seeds
        f.write("\n\nTEST (Individual seeds : GNN vs LR vs DT vs RF)\n")
        f.write("-" * 85 + "\n")
        f.write(f"{'Seed':<6}, {'Model':<12}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            for name, tp, fn, tn, fp, ba, auc in r["Test"]:
                f.write(f"{r['Seed']:<6}, {name:<12}, {tp:<8}, {fn:<8}, {tn:<8}, {fp:<8}, {ba:<8.4f}, {auc:<8.4f}\n")

        # Table 9
        f.write(f"\n\nTable 9: Corrected Statistical Significance ({family}-reserved)\n")
        f.write("-" * 90 + "\n")
        f.write(f"{'Comparison':<15}, {'Mean Difference':<16}, {'95% CI':<22}, Holm-adjusted p-value\n")

        for r, p in zip(summary, p_adjusted):

            comparison = "GNN vs " + r["Baseline"]
            ci = f"[{r['CI_low']:.4f}, {r['CI_high']:.4f}]"

            f.write(f"{comparison:<15}, {r['Mean']:<16.4f}, {ci:<22}, {p:.6g}\n")

        # verification against Table 7
        f.write("\n\nMean BA verification (Table 7)\n")
        f.write("-" * 30 + "\n")
        f.write(f"{'Model':<12}, {'Mean BA':<10}\n")

        for i, model in enumerate(["GNN", "LR", "DT", "RF"]):
            f.write(f"{model:<12}, {results[:, i].mean():<10.4f}\n")

if (0): # multi-seed : Original split : GCN vs LR/RF/GB (enhanced)

    ''' R1-C1 and R3-C1
        40 seeds | Original split | S-reserved | GCN vs LR/RF/GB
        Structural-features | BA/AUC | Mean ± STD
        Structural-features = (normalized-growth-series, group-order,
                               average-degree, mean-distance, diameter) '''

    # para
    family      = 'S'  # S | A | SL2 | PSL2
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    # experiments = [((1, 32, 32), 10, 0.005), ((1, 32, 32), 5, 0.005)]
    #seeds       = list(range(40))
    seeds       = list(range(2))

    folder      = create_folder()
    file_output = f"{folder}/txt-enhanced-baseline-comparison.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    results = []
    results_individual = []

    for seed in seeds:

        print(f"seed = {seed}")

        # data : split
        para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
        train_set, valid_set, test_set = data_split(para_split, data_output)

        # data : structural features
        max_diameter     = GroupFeatures.max_diameter([train_set, valid_set, test_set])
        X_train, y_train = GroupFeatures.extract_dataset(train_set, max_diameter)
        X_valid, y_valid = GroupFeatures.extract_dataset(valid_set, max_diameter)
        X_test, y_test   = GroupFeatures.extract_dataset(test_set, max_diameter)

        # LR
        model_LR = make_pipeline(StandardScaler(), LogisticRegression(max_iter=100, random_state=seed))
        model_LR.fit(X_train, y_train)
        pred_LR = model_LR.predict(X_test)
        prob_LR = model_LR.predict_proba(X_test)[:, 1]

        # RF
        model_RF = RandomForestClassifier(n_estimators=100, random_state=seed)
        model_RF.fit(X_train, y_train)
        pred_RF = model_RF.predict(X_test)
        prob_RF = model_RF.predict_proba(X_test)[:, 1]

        # GB
        model_GB = GradientBoostingClassifier(n_estimators=100, random_state=seed)
        model_GB.fit(X_train, y_train)
        pred_GB = model_GB.predict(X_test)
        prob_GB = model_GB.predict_proba(X_test)[:, 1]

        # models (erase)
        shutil.rmtree("folder/models", ignore_errors=True)
        os.makedirs("folder/models", exist_ok=True)

        # GNN
        train_models(experiments, train_set, seed=seed, model_type=model_type)
        gnn_model, results_valid = valid(valid_set)

        # scores : enhanced baselines
        ba_LR, auc_LR = balanced_accuracy_score(y_test, pred_LR), roc_auc_score(y_test, prob_LR)
        ba_RF, auc_RF = balanced_accuracy_score(y_test, pred_RF), roc_auc_score(y_test, prob_RF)
        ba_GB, auc_GB = balanced_accuracy_score(y_test, pred_GB), roc_auc_score(y_test, prob_GB)

        # scores : GNN
        auc_GNN, cm_GNN = scores_gnn(gnn_model, test_set)
        tn, fp, fn, tp = cm_GNN.ravel()
        ba_GNN = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

        # results : comparison
        results.append((seed, ba_GNN, ba_LR, ba_RF, ba_GB, auc_GNN, auc_LR, auc_RF, auc_GB))

        # results : individual models
        results_test = []
        results_test.append(("GNN", tp, fn, tn, fp, ba_GNN, auc_GNN))

        for name, pred, ba, auc in [("LR", pred_LR, ba_LR, auc_LR), ("RF", pred_RF, ba_RF, auc_RF), ("GB", pred_GB, ba_GB, auc_GB)]:
            tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
            results_test.append((name, tp, fn, tn, fp, ba, auc))

        results_individual.append({"Seed": seed, "Max diameter": max_diameter, "Valid": results_valid, "Test": results_test})

    # summary
    scores = np.array(results)[:, 1:]
    avg    = np.mean(scores, axis=0)
    std    = np.std(scores, axis=0)

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Enhanced baseline comparison\n")
        f.write(f"family       = {family}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")
        f.write("Features     = normalized-growth-series, group-order, average-degree, mean-distance, diameter\n")
        f.write("LR           = StandardScaler + LogisticRegression(max_iter=100)\n")
        f.write("RF           = RandomForestClassifier(n_estimators=100)\n")
        f.write("GB           = GradientBoostingClassifier(n_estimators=100)\n")

        # validation : individual seeds
        f.write("\n\nVALID (Individual seeds)\n")
        f.write("-" * 90 + "\n")
        f.write(f"{'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test : individual seeds
        f.write("\n\nTEST (Individual seeds : GNN vs LR vs RF vs GB)\n")
        f.write("-" * 85 + "\n")
        f.write(f"{'Seed':<6}, {'Model':<12}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            for name, tp, fn, tn, fp, ba, auc in r["Test"]:
                f.write(f"{r['Seed']:<6}, {name:<12}, {tp:<8}, {fn:<8}, {tn:<8}, {fp:<8}, {ba:<8.4f}, {auc:<8.4f}\n")

        # summary : comparison
        f.write(f"\n\nSUMMARY (Enhanced baselines : {family}-reserved)\n")

        columns = ["Seed", "BA_GNN", "BA_LR", "BA_RF", "BA_GB", "AUC_GNN", "AUC_LR", "AUC_RF", "AUC_GB"]
        header = ", ".join(f"{v:<8}" for v in columns)

        f.write(header + "\n")
        f.write("-" * len(header) + "\n")

        for seed, *scores in results:
            f.write(f"{seed:<8d}, " + ", ".join(f"{v:<8.4f}" for v in scores) + "\n")

        f.write("-" * len(header) + "\n")
        f.write(f"{'AVG':<8}, " + ", ".join(f"{v:<8.4f}" for v in avg) + "\n")
        f.write(f"{'STD':<8}, " + ", ".join(f"{v:<8.4f}" for v in std) + "\n")

if (0): # multi-seed : R1-C4 : Cross-Generating-Set Evaluation : single

    '''
    EXP1: Train/Valid P0, Test P1
    EXP2: Train/Valid P1, Test P0
    EXP3: Randomly select P0 or P1 for each group and seed.
    '''

    # para
    random_gen      = False
    protocol_train  = 0
    protocol_test   = 1
    reserved_family = None  # S | A | None | SL2_ | PSL2_ | D
    # seedsGNN        = list(range(40))
    seedsGNN        = list(range(2))
    model_type      = GroupGCN
    experiments     = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]

    folder      = create_folder()
    file_output = f"{folder}/txt-cross-generating-set.txt"
    data_input  = "data.csv"
    data_P0     = f"{folder}/protocol-0.pt"
    data_P1     = f"{folder}/protocol-1.pt"
    data_mixed  = f"{folder}/data-mixed.pt"
    data_train  = f"{folder}/protocol-{protocol_train}.pt"
    data_test   = f"{folder}/protocol-{protocol_test}.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_P0, alt=False)
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_P1, alt=True)

    # data : verification
    dataset0 = torch.load(data_P0, weights_only=False)
    dataset1 = torch.load(data_P1, weights_only=False)

    assert [(g, y) for g, y, _ in dataset0] == [(g, y) for g, y, _ in dataset1]

    # results
    results = []
    results_individual = []

    # seeds
    for seed in seedsGNN:

        print(f"\nSeed: {seed}")

        # data : split
        para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": reserved_family}

        if random_gen:

            # data : create mixed
            rng = random.Random(seed)
            mixed = [rng.choice([g0, g1]) for g0, g1 in zip(dataset0, dataset1)]
            torch.save(mixed, data_mixed)

            train_set, valid_set, test_set = data_split(para_split, data_mixed)

        else:

            train_set, valid_set, test_original = data_split(para_split, data_train)
            _, _, test_set = data_split(para_split, data_test)

            assert [(g, y) for g, y, _ in test_original] == [(g, y) for g, y, _ in test_set]

        # models (erase)
        shutil.rmtree("folder/models", ignore_errors=True)
        os.makedirs("folder/models", exist_ok=True)

        # GNN
        train_models(experiments, train_set, seed=seed, model_type=model_type)
        gnn_model, results_valid = valid(valid_set)

        # scores
        results_test = test(gnn_model, test_set)

        ba  = results_test["BA"]
        auc = results_test["AUC"]

        results.append((ba, auc))
        results_individual.append({"Seed": seed, "Valid": results_valid, "Test": results_test})

        print(f"BA = {ba:.4f}, AUC = {auc:.4f}")

    # statistics
    mean = np.mean(results, axis=0)
    std  = np.std(results, axis=0, ddof=1)
    ci_low, ci_high = confidence_interval(mean, std, len(results))

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ             = Cross-Generating-Set Evaluation\n")
        f.write(f"random_gen      = {random_gen}\n")
        f.write(f"protocol_train  = {protocol_train}\n")
        f.write(f"protocol_test   = {protocol_test}\n")
        f.write(f"reserved_family = {reserved_family}\n")
        f.write(f"seeds           = {seedsGNN}\n")
        f.write(f"experiments     = {experiments}\n")
        f.write("seed_weights    = seed_split\n")
        f.write("R               = 2000\n")

        # validation : individual seeds
        f.write("\n\nVALID (Individual seeds)\n")
        f.write("-" * 90 + "\n")
        f.write(f"{'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test : individual seeds
        f.write("\n\nTEST (Individual seeds)\n")
        f.write("-" * 75 + "\n")
        f.write(f"{'Seed':<6}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            s = r["Test"]
            f.write(f"{r['Seed']:<6}, {s['TP']:<8}, {s['FN']:<8}, {s['TN']:<8}, {s['FP']:<8}, {s['BA']:<8.4f}, {s['AUC']:<8.4f}\n")

        # summary
        f.write("\n\nSUMMARY\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'Metric':<10}, {'Mean':<10}, {'STD':<10}, {'CI_Low':<10}, {'CI_High':<10}\n")

        for i, metric in enumerate(["BA", "AUC"]):
            f.write(f"{metric:<10}, {mean[i]:<10.4f}, {std[i]:<10.4f}, {ci_low[i]:<10.4f}, {ci_high[i]:<10.4f}\n")

if (0): # multi-seed : R1-C4 : Cross-Generating-Set Evaluation : experiments

    '''
    EXP1: Train/Valid P0, Test P1
    EXP2: Train/Valid P1, Test P0
    EXP3: Randomly select P0 or P1 for each group and seed.
    '''

    # para
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    # seedsGNN    = list(range(40))
    seedsGNN    = list(range(2))

    exps = [
        # S-reserved
        (False, 0, 1, "S", seedsGNN),
        (False, 1, 0, "S", seedsGNN),
        (True,  0, 1, "S", seedsGNN),

        # A-reserved
        (False, 0, 1, "A", seedsGNN),
        (False, 1, 0, "A", seedsGNN),
        (True,  0, 1, "A", seedsGNN),

        # No reserved
        (False, 0, 1, None, seedsGNN),
        (False, 1, 0, None, seedsGNN),
        (True,  0, 1, None, seedsGNN)
    ]

    folder      = create_folder()
    file_output = f"{folder}/txt-cross-generating-set-experiments.txt"
    data_input  = "data.csv"
    data_P0     = f"{folder}/protocol-0.pt"
    data_P1     = f"{folder}/protocol-1.pt"
    data_mixed  = f"{folder}/data-mixed.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_P0, alt=False)
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_P1, alt=True)

    # data : verification
    dataset0 = torch.load(data_P0, weights_only=False)
    dataset1 = torch.load(data_P1, weights_only=False)

    assert [(g, y) for g, y, _ in dataset0] == [(g, y) for g, y, _ in dataset1]

    # results
    summary = []
    results_individual = []

    # experiments
    for random_gen, protocol_train, protocol_test, reserved_family, seeds in exps:

        print(f"Random: {random_gen}, Input: P{protocol_train}, Test: P{protocol_test}, Reserved: {reserved_family}, Seeds: {len(seeds)}")

        data_train = f"{folder}/protocol-{protocol_train}.pt"
        data_test  = f"{folder}/protocol-{protocol_test}.pt"

        dataset_train = torch.load(data_train, weights_only=False)
        dataset_test  = torch.load(data_test, weights_only=False)

        results = []

        for seed in seeds:

            print(f"\nSeed: {seed}")

            # data : split
            para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": reserved_family}

            if random_gen:

                # data : create mixed
                rng = random.Random(seed)
                mixed = [rng.choice([g0, g1]) for g0, g1 in zip(dataset_train, dataset_test)]
                torch.save(mixed, data_mixed)

                train_set, valid_set, test_set = data_split(para_split, data_mixed)

            else:

                train_set, valid_set, test_original = data_split(para_split, data_train)
                _, _, test_set = data_split(para_split, data_test)

                assert [(g, y) for g, y, _ in test_original] == [(g, y) for g, y, _ in test_set]

            # models (erase)
            shutil.rmtree("folder/models", ignore_errors=True)
            os.makedirs("folder/models", exist_ok=True)

            # GNN
            train_models(experiments, train_set, seed=seed, model_type=model_type)
            gnn_model, results_valid = valid(valid_set)

            # scores
            results_test = test(gnn_model, test_set)

            ba  = results_test["BA"]
            auc = results_test["AUC"]

            results.append((ba, auc))
            results_individual.append({"Random": random_gen, "Input": protocol_train, "Test_protocol": protocol_test, "Reserved": reserved_family, "Seed": seed, "Valid": results_valid, "Test": results_test})

            print(f"BA = {ba:.4f}, AUC = {auc:.4f}")

        # statistics
        mean = np.mean(results, axis=0)
        std  = np.std(results, axis=0, ddof=1)
        ci_low, ci_high = confidence_interval(mean, std, len(results))

        summary.append({"Random": random_gen, "Input": protocol_train, "Test": protocol_test, "Reserved": reserved_family, "Seeds": len(seeds), "Mean": mean, "STD": std, "CI_low": ci_low, "CI_high": ci_high})

    # R1-C4 : Degree-family dependence (NMI)
    nmi_P0, nmi_P1, nmi_mean, nmi_std = degree_family_analysis(data_P0, data_P1)

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Cross-Generating-Set Evaluation\n")
        f.write(f"exps         = {exps}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write(f"seeds        = {seedsGNN}\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")

        # validation : individual seeds
        f.write("\n\nVALID (Individual seeds)\n")
        f.write("-" * 140 + "\n")
        f.write(f"{'Random':<8}, {'Input':<8}, {'Test':<8}, {'Reserved':<10}, {'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{str(r['Random']):<8}, {r['Input']:<8}, {r['Test_protocol']:<8}, {str(r['Reserved']):<10}, {r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test : individual seeds
        f.write("\n\nTEST (Individual seeds)\n")
        f.write("-" * 120 + "\n")
        f.write(f"{'Random':<8}, {'Input':<8}, {'Test':<8}, {'Reserved':<10}, {'Seed':<6}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            s = r["Test"]
            f.write(f"{str(r['Random']):<8}, {r['Input']:<8}, {r['Test_protocol']:<8}, {str(r['Reserved']):<10}, {r['Seed']:<6}, {s['TP']:<8}, {s['FN']:<8}, {s['TN']:<8}, {s['FP']:<8}, {s['BA']:<8.4f}, {s['AUC']:<8.4f}\n")

        # summary
        f.write("\n\nSUMMARY (Cross-Generating-Set Evaluation)\n")

        headers = ["Random", "Input", "Test", "Reserved", "Seeds", "BA_Mean", "BA_STD", "BA_CI_L", "BA_CI_H", "AUC_Mean", "AUC_STD", "AUC_CI_L", "AUC_CI_H"]
        widths  = [10] * len(headers)
        header  = ", ".join(f"{h:<{w}}" for h, w in zip(headers, widths))

        f.write(header + "\n")
        f.write("-" * len(header) + "\n")

        for r in summary:

            mean    = r["Mean"]
            std     = r["STD"]
            ci_low  = r["CI_low"]
            ci_high = r["CI_high"]

            values = [mean[0], std[0], ci_low[0], ci_high[0], mean[1], std[1], ci_low[1], ci_high[1]]

            f.write(f"{str(r['Random']):<10}, {r['Input']:<10}, {r['Test']:<10}, {str(r['Reserved']):<10}, {r['Seeds']:<10}, " + ", ".join(f"{v:<10.4f}" for v in values) + "\n")

        # degree-family dependence
        f.write("\n\nDEGREE-FAMILY DEPENDENCE (NMI)\n")
        f.write("Seeds : 40\n")
        f.write(f"P0    : {nmi_P0:.4f}\n")
        f.write(f"P1    : {nmi_P1:.4f}\n")
        f.write(f"Mixed : {nmi_mean:.4f} +- {nmi_std:.4f}\n")

if (0): # multi-seed : Isom-Controlled : R1-C3 : exp-1

    # para
    configs     = [('S', False), ('S', True), ('A', False), ('A', True)]
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    # seeds       = list(range(40))
    seeds       = list(range(2))

    folder      = create_folder()
    file_output = f"{folder}/txt-isomorphism-comparison.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    summary = []
    results_individual = []

    for family, controlled in configs:

        results = []

        for seed in seeds:

            print(f"Family: {family}, Controlled: {controlled}, Seed: {seed}")

            # data : split
            para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}

            if controlled:
                train_set, valid_set, test_set = data_split_iso_groups(para_split, data_output)
            else:
                train_set, valid_set, test_set = data_split(para_split, data_output)

            for dataset in [train_set, valid_set, test_set]:
                assert len(set(row[1] for row in dataset)) == 2

            # models (erase)
            shutil.rmtree("folder/models", ignore_errors=True)
            os.makedirs("folder/models", exist_ok=True)

            # GNN
            train_models(experiments, train_set, seed=seed, model_type=model_type)
            gnn_model, results_valid = valid(valid_set)

            # scores
            results_test = test(gnn_model, test_set)
            ba  = results_test["BA"]
            auc = results_test["AUC"]

            results.append((ba, auc))
            results_individual.append({"Family": family, "Controlled": controlled, "Seed": seed, "Valid": results_valid, "Test": results_test})

        # statistics
        mean = np.mean(results, axis=0)
        std  = np.std(results, axis=0, ddof=1)
        ci_low, ci_high = confidence_interval(mean, std, len(results))

        summary.append({"Family": family, "Controlled": controlled, "Mean": mean, "STD": std, "CI_low": ci_low, "CI_high": ci_high})

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Isomorphism-controlled evaluation\n")
        f.write(f"configs      = {configs}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")

        # validation
        f.write("\n\nVALID (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Controlled':<12}, {'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<8}, {'Rate':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Family']:<8}, {str(r['Controlled']):<12}, {r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<8}, {rate:<8}, {ba:<8.4f}, {auc:<8.4f}\n")

        # test
        f.write("\n\nTEST (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Controlled':<12}, {'Seed':<6}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            s = r["Test"]
            f.write(f"{r['Family']:<8}, {str(r['Controlled']):<12}, {r['Seed']:<6}, {s['TP']:<8}, {s['FN']:<8}, {s['TN']:<8}, {s['FP']:<8}, {s['BA']:<8.4f}, {s['AUC']:<8.4f}\n")

        # summary
        f.write("\n\nSUMMARY (Isomorphism-controlled evaluation)\n")
        f.write(f"{'Family':<8}, {'Controlled':<12}, {'BA (Mean +- STD)':<20}, {'BA (95% CI)':<22}, {'AUC (Mean +- STD)':<20}, {'AUC (95% CI)':<22}\n")

        for r in summary:

            mean    = r["Mean"]
            std     = r["STD"]
            ci_low  = r["CI_low"]
            ci_high = r["CI_high"]

            ba_score  = f"{mean[0]:.4f} +- {std[0]:.4f}"
            auc_score = f"{mean[1]:.4f} +- {std[1]:.4f}"
            ba_ci     = f"[{ci_low[0]:.4f} - {ci_high[0]:.4f}]"
            auc_ci    = f"[{ci_low[1]:.4f} - {ci_high[1]:.4f}]"

            f.write(f"{r['Family']:<8}, {str(r['Controlled']):<12}, {ba_score:<20}, {ba_ci:<22}, {auc_score:<20}, {auc_ci:<22}\n")

if (0): # multi-seed : Isom-Controlled : R1-C3 : exp-2

    # para
    configs     = ["S", "A", "SL2", "PSL2"]
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    # seeds       = list(range(40))
    seeds       = list(range(2))

    folder      = create_folder()
    file_output = f"{folder}/txt-iso-model-comparison.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    summary = []
    results_individual = []

    for family in configs:

        results = []

        for seed in seeds:

            print(f"Family: {family}, Seed: {seed}")

            # data : split
            para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
            train_set, valid_set, test_set = data_split_iso_groups(para_split, data_output)

            for dataset in [train_set, valid_set, test_set]:
                assert len(set(row[1] for row in dataset)) == 2

            # models (erase)
            shutil.rmtree("folder/models", ignore_errors=True)
            os.makedirs("folder/models", exist_ok=True)

            # GNN
            train_models(experiments, train_set, seed=seed, model_type=model_type)
            gnn_model, results_valid = valid(valid_set)

            # scores : GNN
            auc_gnn, cm = scores_gnn(gnn_model, test_set)
            tn, fp, fn, tp = cm.ravel()
            ba_gnn = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

            results_test = []
            results_test.append(("GNN", tp, fn, tn, fp, ba_gnn, auc_gnn))

            # basic baselines : LR
            X_train_lr, y_train = lr_features(train_set, log_order=True)
            lr_model = LogisticRegression(max_iter=1000)
            lr_model.fit(X_train_lr, y_train)

            # basic baselines : DT and RF
            X_train, y_train = lr_features(train_set)

            dt_model = DecisionTreeClassifier(max_depth=3, random_state=seed)
            dt_model.fit(X_train, y_train)

            rf_model = RandomForestClassifier(n_estimators=100, random_state=seed)
            rf_model.fit(X_train, y_train)

            # scores : basic baselines
            X_lr, y = lr_features(test_set, log_order=True)
            X, _ = lr_features(test_set)

            pred_lr = lr_model.predict(X_lr)
            pred_dt = dt_model.predict(X)
            pred_rf = rf_model.predict(X)

            ba_lr  = balanced_accuracy_score(y, pred_lr)
            auc_lr = roc_auc_score(y, lr_model.predict_proba(X_lr)[:, 1])
            ba_dt  = balanced_accuracy_score(y, pred_dt)
            auc_dt = roc_auc_score(y, dt_model.predict_proba(X)[:, 1])
            ba_rf  = balanced_accuracy_score(y, pred_rf)
            auc_rf = roc_auc_score(y, rf_model.predict_proba(X)[:, 1])

            for name, pred, ba, auc in [("LR", pred_lr, ba_lr, auc_lr), ("DT", pred_dt, ba_dt, auc_dt), ("RF", pred_rf, ba_rf, auc_rf)]:
                tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
                results_test.append((name, tp, fn, tn, fp, ba, auc))

            # enhanced baselines : structural features
            max_diameter     = GroupFeatures.max_diameter([train_set, valid_set, test_set])
            X_train, y_train = GroupFeatures.extract_dataset(train_set, max_diameter)
            X_valid, y_valid = GroupFeatures.extract_dataset(valid_set, max_diameter)
            X_test, y_test   = GroupFeatures.extract_dataset(test_set, max_diameter)

            # LR_ext
            model_LR = make_pipeline(StandardScaler(), LogisticRegression(max_iter=100, random_state=seed))
            model_LR.fit(X_train, y_train)
            pred_LR = model_LR.predict(X_test)
            prob_LR = model_LR.predict_proba(X_test)[:, 1]

            # RF_ext
            model_RF = RandomForestClassifier(n_estimators=100, random_state=seed)
            model_RF.fit(X_train, y_train)
            pred_RF = model_RF.predict(X_test)
            prob_RF = model_RF.predict_proba(X_test)[:, 1]

            # GB_ext
            model_GB = GradientBoostingClassifier(n_estimators=100, random_state=seed)
            model_GB.fit(X_train, y_train)
            pred_GB = model_GB.predict(X_test)
            prob_GB = model_GB.predict_proba(X_test)[:, 1]

            # scores : enhanced baselines
            ba_lr_ext  = balanced_accuracy_score(y_test, pred_LR)
            auc_lr_ext = roc_auc_score(y_test, prob_LR)
            ba_rf_ext  = balanced_accuracy_score(y_test, pred_RF)
            auc_rf_ext = roc_auc_score(y_test, prob_RF)
            ba_gb_ext  = balanced_accuracy_score(y_test, pred_GB)
            auc_gb_ext = roc_auc_score(y_test, prob_GB)

            for name, pred, ba, auc in [("LR_ext", pred_LR, ba_lr_ext, auc_lr_ext), ("RF_ext", pred_RF, ba_rf_ext, auc_rf_ext), ("GB_ext", pred_GB, ba_gb_ext, auc_gb_ext)]:
                tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
                results_test.append((name, tp, fn, tn, fp, ba, auc))

            # results
            results.append((ba_gnn, auc_gnn, ba_lr, auc_lr, ba_dt, auc_dt, ba_rf, auc_rf, ba_lr_ext, auc_lr_ext, ba_rf_ext, auc_rf_ext, ba_gb_ext, auc_gb_ext))
            results_individual.append({"Family": family, "Seed": seed, "Valid": results_valid, "Test": results_test})

        # statistics
        mean = np.mean(results, axis=0)
        std  = np.std(results, axis=0, ddof=1)
        ci_low, ci_high = confidence_interval(mean, std, len(results))

        summary.append({"Family": family, "Mean": mean, "STD": std, "CI_low": ci_low, "CI_high": ci_high})

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Isomorphism-controlled model comparison\n")
        f.write(f"configs      = {configs}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")

        # validation
        f.write("\n\nVALID (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<8}, {'Rate':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Family']:<8}, {r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<8}, {rate:<8}, {ba:<8.4f}, {auc:<8.4f}\n")

        # test
        f.write("\n\nTEST (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Seed':<6}, {'Model':<12}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            for name, tp, fn, tn, fp, ba, auc in r["Test"]:
                f.write(f"{r['Family']:<8}, {r['Seed']:<6}, {name:<12}, {tp:<8}, {fn:<8}, {tn:<8}, {fp:<8}, {ba:<8.4f}, {auc:<8.4f}\n")

        # summary
        f.write("\n\nSUMMARY (Isomorphism-controlled model comparison)\n")
        f.write(f"{'Family':<8}, {'Subset':<12}, {'Model':<12}, {'BA (Mean +- STD)':<20}, {'BA (95% CI)':<22}, {'AUC (Mean +- STD)':<20}, {'AUC (95% CI)':<22}\n")

        for r in summary:

            mean    = r["Mean"]
            std     = r["STD"]
            ci_low  = r["CI_low"]
            ci_high = r["CI_high"]

            for i, model in enumerate(["GNN", "LR", "DT", "RF", "LR_ext", "RF_ext", "GB_ext"]):

                j = 2 * i

                ba_score  = f"{mean[j]:.4f} +- {std[j]:.4f}"
                auc_score = f"{mean[j+1]:.4f} +- {std[j+1]:.4f}"
                ba_ci     = f"[{ci_low[j]:.4f} - {ci_high[j]:.4f}]"
                auc_ci    = f"[{ci_low[j+1]:.4f} - {ci_high[j+1]:.4f}]"

                f.write(f"{r['Family']:<8}, {'Combined':<12}, {model:<12}, {ba_score:<20}, {ba_ci:<22}, {auc_score:<20}, {auc_ci:<22}\n")

if (0): # multi-seed : Isom-Controlled : R1-C3 : exp-2b : Test-Subset Evaluation

    # para
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    # seedsGNN    = list(range(40))
    seedsGNN    = list(range(2))
    configs     = ["S", "A", "SL2", "PSL2"]
    metrics     = ["BA", "AUC", "TN", "FP", "FN", "TP", "Solvable recall", "Non-solvable recall"]

    folder      = create_folder()
    file_output = f"{folder}/txt-iso-test-subsets.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    # metrics
    def get_metrics(auc, cm):

        tn, fp, fn, tp = cm.ravel()

        recall_solvable     = tp / (tp + fn) if (tp + fn) else np.nan
        recall_non_solvable = tn / (tn + fp) if (tn + fp) else np.nan
        ba = 0.5 * (recall_solvable + recall_non_solvable)

        return [ba, auc, tn, fp, fn, tp, recall_solvable, recall_non_solvable]

    summary = []
    results_individual = []

    for reserved_family in configs:

        # results
        results_combined     = []
        results_reserved     = []
        results_non_reserved = []

        # 40 seeds
        for seed in seedsGNN:

            print(f"\nFamily: {reserved_family}, Seed: {seed}")

            # data : split
            para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": reserved_family}
            train_set, valid_set, test_set = data_split_iso_groups(para_split, data_output)

            # reserved & non-reserved subsets
            test_reserved     = [item for item in test_set if any(re.fullmatch(rf"{reserved_family}_?\d+", part) for part in item[0].split("x"))]
            test_non_reserved = [item for item in test_set if not any(re.fullmatch(rf"{reserved_family}_?\d+", part) for part in item[0].split("x"))]

            assert len(test_reserved) + len(test_non_reserved) == len(test_set)
            assert len(test_reserved) > 0 and len(test_non_reserved) > 0

            # models (erase)
            shutil.rmtree("folder/models", ignore_errors=True)
            os.makedirs("folder/models", exist_ok=True)

            # GNN
            train_models(experiments, train_set, seed=seed, model_type=model_type)
            gnn_model, results_valid = valid(valid_set)

            # reserved
            auc_r, cm_r = scores_gnn(gnn_model, test_reserved)
            reserved = get_metrics(auc_r, cm_r)
            results_reserved.append(reserved)

            # non-reserved
            auc_n, cm_n = scores_gnn(gnn_model, test_non_reserved)
            non_reserved = get_metrics(auc_n, cm_n)
            results_non_reserved.append(non_reserved)

            # combined
            gnn_auc, cm_c = scores_gnn(gnn_model, test_set)
            combined = get_metrics(gnn_auc, cm_c)
            results_combined.append(combined)

            assert np.array_equal(cm_c, cm_r + cm_n)

            # results : individual seeds
            results_individual.append({"Family": reserved_family, "Seed": seed, "Valid": results_valid, "Combined": combined, "Reserved": reserved, "Non-reserved": non_reserved})

            print(f"GNN BA: {combined[0]:.4f}")

        # convert to arrays
        results_combined     = np.array(results_combined)
        results_reserved     = np.array(results_reserved)
        results_non_reserved = np.array(results_non_reserved)

        # statistics
        for j, metric in enumerate(metrics):

            scores = []
            intervals = []

            for arr in [results_combined, results_reserved, results_non_reserved]:

                v = arr[:, j]
                v = v[np.isfinite(v)]

                if len(v) == 0:
                    score = "N/A"
                    ci    = "N/A"

                elif len(v) == 1:
                    score = f"{v[0]:.4f} +- N/A"
                    ci    = "N/A"

                else:
                    mean = np.mean(v)
                    std  = np.std(v, ddof=1)
                    ci_low, ci_high = confidence_interval(mean, std, len(v))

                    score = f"{mean:.4f} +- {std:.4f}"
                    ci    = f"[{ci_low:.4f} - {ci_high:.4f}]"

                scores.append(score)
                intervals.append(ci)

            summary.append({"Family": reserved_family, "Metric": metric, "Scores": scores, "Intervals": intervals})

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Isomorphism-controlled test-subset evaluation\n")
        f.write(f"configs      = {configs}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write(f"seeds        = {seedsGNN}\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")

        # validation
        f.write("\n\nVALID (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<8}, {'Rate':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Family']:<8}, {r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<8}, {rate:<8}, {ba:<8.4f}, {auc:<8.4f}\n")

        # test
        f.write("\n\nTEST (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Seed':<6}, {'Subset':<16}, {'TP':<6}, {'FN':<6}, {'TN':<6}, {'FP':<6}, {'BA':<8}, {'AUC':<8}, {'Solvable recall':<18}, {'Non-solvable recall':<20}\n")

        for r in results_individual:

            for subset in ["Combined", "Reserved", "Non-reserved"]:

                ba, auc, tn, fp, fn, tp, recall_s, recall_ns = r[subset]

                f.write(f"{r['Family']:<8}, {r['Seed']:<6}, {subset:<16}, {tp:<6}, {fn:<6}, {tn:<6}, {fp:<6}, {ba:<8.4f}, {auc:<8.4f}, {recall_s:<18.4f}, {recall_ns:<20.4f}\n")

        # summary
        f.write("\n\nSUMMARY (Isomorphism-controlled test-subset evaluation)\n")

        for family in configs:

            f.write(f"\n{family}-reserved ({len(seedsGNN)} seeds)\n")
            f.write(f"{'Metric':<40}, {'Combined':<24}, {'Reserved':<24}, {'Non-reserved':<24}\n")

            for r in summary:

                if r["Family"] != family:
                    continue

                metric = r["Metric"]

                f.write(f"{metric + ' (Mean +- STD)':<40}, " + ", ".join(f"{x:<24}" for x in r["Scores"]) + "\n")
                f.write(f"{metric + ' (95% CI)':<40}, " + ", ".join(f"{x:<24}" for x in r["Intervals"]) + "\n")



# ---------------------------------------------------------
if (0): # Exp 1 : R1 C3 : Iso-Controlled : Comparison with Original Splits

    # para
    configs     = [('S', False), ('S', True), ('A', False), ('A', True)]
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    # seeds       = list(range(40))
    seeds       = list(range(2))

    folder      = create_folder()
    file_output = f"{folder}/txt-isomorphism-comparison.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    # results
    summary = []
    results_individual = []

    # experiments
    for family, controlled in configs:

        results = []

        for seed in seeds:

            print(f"Family: {family}, Controlled: {controlled}, Seed: {seed}")

            # data : split
            para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}

            if controlled:
                train_set, valid_set, test_set = data_split_iso_groups(para_split, data_output)
            else:
                train_set, valid_set, test_set = data_split(para_split, data_output)

            for dataset in [train_set, valid_set, test_set]:
                assert len(set(row[1] for row in dataset)) == 2

            # models (erase)
            shutil.rmtree("folder/models", ignore_errors=True)
            os.makedirs("folder/models", exist_ok=True)

            # GNN
            train_models(experiments, train_set, seed=seed, model_type=model_type)
            gnn_model, results_valid = valid(valid_set)

            # scores
            results_test = test(gnn_model, test_set)

            ba  = results_test["BA"]
            auc = results_test["AUC"]

            results.append((ba, auc))
            results_individual.append({"Family": family, "Controlled": controlled, "Seed": seed, "Valid": results_valid, "Test": results_test})

            print(f"BA = {ba:.4f}, AUC = {auc:.4f}")

        # statistics
        mean = np.mean(results, axis=0)
        std  = np.std(results, axis=0, ddof=1)
        ci_low, ci_high = confidence_interval(mean, std, len(results))

        summary.append({"Family": family, "Controlled": controlled, "Mean": mean, "STD": std, "CI_low": ci_low, "CI_high": ci_high})

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Isomorphism-controlled evaluation\n")
        f.write(f"configs      = {configs}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")
        f.write("feature_type = both\n")

        # validation : individual seeds
        f.write("\n\nVALID (Individual seeds)\n")
        f.write("-" * 120 + "\n")
        f.write(f"{'Family':<8}, {'Controlled':<12}, {'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Family']:<8}, {str(r['Controlled']):<12}, {r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test : individual seeds
        f.write("\n\nTEST (Individual seeds)\n")
        f.write("-" * 100 + "\n")
        f.write(f"{'Family':<8}, {'Controlled':<12}, {'Seed':<6}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            s = r["Test"]
            f.write(f"{r['Family']:<8}, {str(r['Controlled']):<12}, {r['Seed']:<6}, {s['TP']:<8}, {s['FN']:<8}, {s['TN']:<8}, {s['FP']:<8}, {s['BA']:<8.4f}, {s['AUC']:<8.4f}\n")

        # summary
        f.write("\n\nSUMMARY (Isomorphism-controlled evaluation)\n")
        f.write("-" * 110 + "\n")
        f.write(f"{'Family':<8}, {'Controlled':<12}, {'BA (Mean +- STD)':<20}, {'BA (95% CI)':<22}, {'AUC (Mean +- STD)':<20}, {'AUC (95% CI)':<22}\n")

        for r in summary:

            mean    = r["Mean"]
            std     = r["STD"]
            ci_low  = r["CI_low"]
            ci_high = r["CI_high"]

            ba_stats  = f"{mean[0]:.4f} +- {std[0]:.4f}"
            ba_ci     = f"[{ci_low[0]:.4f} - {ci_high[0]:.4f}]"
            auc_stats = f"{mean[1]:.4f} +- {std[1]:.4f}"
            auc_ci    = f"[{ci_low[1]:.4f} - {ci_high[1]:.4f}]"

            f.write(f"{r['Family']:<8}, {str(r['Controlled']):<12}, {ba_stats:<20}, {ba_ci:<22}, {auc_stats:<20}, {auc_ci:<22}\n")

if (0): # Exp 2 : R1 C3 : Iso-Controlled : Ablation Studies : Node-Feature Ablation

    # para
    families    = ['S', 'A']
    # seeds       = list(range(40))
    seeds       = list(range(2))
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    features    = ['both', 'degree', 'distance', 'constant']

    folder      = create_folder()
    file_output = f"{folder}/txt-iso-node-feature-ablation.txt"
    data_input  = "data.csv"
    data_files  = {feature: f"{folder}/data-{feature}.pt" for feature in features}

    # data : create
    if True:
        print("data (create)")

        for feature in features:
            print(f"Feature: {feature}")
            data_create(R=2000, feature_type=feature, input_file=data_input, output_file=data_files[feature], alt=False)

    # results
    summary = []
    results_individual = []

    # experiments
    for family in families:

        for config in features:

            results = []

            for seed in seeds:

                print(f"Family: {family}, Feature: {config}, Seed: {seed}")

                # data : split
                para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
                train_set, valid_set, test_set = data_split_iso_groups(para_split, data_files[config])

                for dataset in [train_set, valid_set, test_set]:
                    assert len(set(row[1] for row in dataset)) == 2

                # architecture
                dim_input   = train_set[0][2].x.shape[1]
                experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

                # models (erase)
                shutil.rmtree("folder/models", ignore_errors=True)
                os.makedirs("folder/models", exist_ok=True)

                # GNN
                train_models(experiments, train_set, seed=seed, model_type=model_type)
                gnn_model, results_valid = valid(valid_set)

                # scores
                results_test = test(gnn_model, test_set)

                ba  = results_test["BA"]
                auc = results_test["AUC"]

                results.append((ba, auc))
                results_individual.append({"Family": family, "Feature": config, "Seed": seed, "Valid": results_valid, "Test": results_test})

                print(f"BA = {ba:.4f}, AUC = {auc:.4f}")

            # statistics
            values = np.array(results)
            values = values[np.isfinite(values).all(axis=1)]

            count = len(values)
            mean  = np.mean(values, axis=0) if count else np.full(2, np.nan)
            std   = np.std(values, axis=0, ddof=1) if count > 1 else np.full(2, np.nan)

            low, high = confidence_interval(mean, std, count) if count > 1 else (std, std)

            summary.append({"Family": family, "Feature": config, "Count": count, "Mean": mean, "STD": std, "CI_low": low, "CI_high": high})

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Iso-Controlled Node-Feature Ablation\n")
        f.write(f"families     = {families}\n")
        f.write(f"features     = {features}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write("experiments  = ((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")

        # validation : individual seeds
        f.write("\n\nVALID (Individual seeds)\n")
        f.write("-" * 120 + "\n")
        f.write(f"{'Family':<8}, {'Feature':<12}, {'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Family']:<8}, {r['Feature']:<12}, {r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test : individual seeds
        f.write("\n\nTEST (Individual seeds)\n")
        f.write("-" * 100 + "\n")
        f.write(f"{'Family':<8}, {'Feature':<12}, {'Seed':<6}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            s = r["Test"]
            f.write(f"{r['Family']:<8}, {r['Feature']:<12}, {r['Seed']:<6}, {s['TP']:<8}, {s['FN']:<8}, {s['TN']:<8}, {s['FP']:<8}, {s['BA']:<8.4f}, {s['AUC']:<8.4f}\n")

        # summary
        f.write("\n\nSUMMARY (Node-Feature Ablation)\n")

        headers = ["Family", "Feature", "BA Mean", "BA STD", "BA CI Low", "BA CI High", "AUC Mean", "AUC STD", "AUC CI Low", "AUC CI High"]
        widths  = [8, 12, 10, 10, 10, 10, 10, 10, 10, 11]
        header  = ", ".join(f"{h:<{w}}" for h, w in zip(headers, widths))

        f.write(header + "\n")
        f.write("-" * len(header) + "\n")

        for r in summary:

            mean = r["Mean"]
            std  = r["STD"]
            low  = r["CI_low"]
            high = r["CI_high"]

            f.write(f"{r['Family']:<8}, {r['Feature']:<12}, {mean[0]:<10.4f}, {std[0]:<10.4f}, {low[0]:<10.4f}, {high[0]:<10.4f}, {mean[1]:<10.4f}, {std[1]:<10.4f}, {low[1]:<10.4f}, {high[1]:<11.4f}\n")

if (0): # Exp 3 : R1 C3 : Iso-Controlled : Ablation Studies : Architecture and Pooling Ablation

    # para
    families    = ['S'] # ['S', 'A']
    # seeds       = list(range(40))
    seeds       = list(range(2))
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    configs     = [(arch, layers, pooling) for arch in ["GCN", "GIN", "SAGE"] for layers in [1, 2, 3] for pooling in ["mean", "max", "sum"]]

    folder      = create_folder()
    file_output = f"{folder}/txt-iso-architecture-ablation.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    # results
    summary = []
    results_individual = []

    # experiments
    for family in families:
        for config in configs:

            results = []
            for seed in seeds:

                print(f"Family: {family}, Configuration: {config}, Seed: {seed}")

                # data : split
                para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
                train_set, valid_set, test_set = data_split_iso_groups(para_split, data_output)

                for dataset in [train_set, valid_set, test_set]:
                    assert len(set(row[1] for row in dataset)) == 2

                # GNN
                set_seed(seed)
                model = GroupGCN_Ablation(dim_input=2, dim_hidden=32, dim_output=32, num_layers=config[1], pooling=config[2], architecture=config[0])
                gnn_model = train(model, train_set, epochs=10, rate=0.005)

                # scores
                auc, cm = scores_gnn(gnn_model, test_set)
                tn, fp, fn, tp = cm.ravel()
                ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp)) if (tp + fn) and (tn + fp) else np.nan

                results.append((ba, auc))
                results_individual.append({"Family": family, "Configuration": config, "Seed": seed, "TP": tp, "FN": fn, "TN": tn, "FP": fp, "BA": ba, "AUC": auc})

                print(f"BA = {ba:.4f}, AUC = {auc:.4f}")

                # memory
                del model, gnn_model
                del train_set, valid_set, test_set, dataset
                gc.collect()

            # statistics
            values = np.array(results)
            values = values[np.isfinite(values).all(axis=1)]

            count = len(values)
            mean  = np.mean(values, axis=0) if count else np.full(2, np.nan)
            std   = np.std(values, axis=0, ddof=1) if count > 1 else np.full(2, np.nan)

            low, high = confidence_interval(mean, std, count) if count > 1 else (std, std)

            summary.append({"Family": family, "Configuration": config, "Count": count, "Mean": mean, "STD": std, "CI_low": low, "CI_high": high})

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Iso-Controlled Architecture and Pooling Ablation\n")
        f.write(f"families     = {families}\n")
        f.write(f"configs      = {configs}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write("architecture = (2, 32, 32)\n")
        f.write("epochs       = 10\n")
        f.write("rate         = 0.005\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")
        f.write("feature_type = both\n")

        # test : individual seeds
        f.write("\n\nTEST (Individual seeds)\n")
        f.write("-" * 120 + "\n")
        f.write(f"{'Family':<8}, {'Configuration':<24}, {'Seed':<6}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            f.write(f"{r['Family']:<8}, {str(r['Configuration']):<24}, {r['Seed']:<6}, {r['TP']:<8}, {r['FN']:<8}, {r['TN']:<8}, {r['FP']:<8}, {r['BA']:<8.4f}, {r['AUC']:<8.4f}\n")

        # summary
        f.write("\n\nSUMMARY (Architecture and Pooling Ablation)\n")

        headers = ["Family", "Configuration", "N", "BA Mean", "BA STD", "BA CI Low", "BA CI High", "AUC Mean", "AUC STD", "AUC CI Low", "AUC CI High"]
        widths  = [8, 24, 5, 10, 10, 10, 10, 10, 10, 10, 11]
        header  = ", ".join(f"{h:<{w}}" for h, w in zip(headers, widths))

        f.write(header + "\n")
        f.write("-" * len(header) + "\n")

        for r in summary:

            mean = r["Mean"]
            std  = r["STD"]
            low  = r["CI_low"]
            high = r["CI_high"]

            f.write(f"{r['Family']:<8}, {str(r['Configuration']):<24}, {r['Count']:<5}, {mean[0]:<10.4f}, {std[0]:<10.4f}, {low[0]:<10.4f}, {high[0]:<10.4f}, {mean[1]:<10.4f}, {std[1]:<10.4f}, {low[1]:<10.4f}, {high[1]:<11.4f}\n")

if (0): # Exp 4 : R1 C3 : Iso-Controlled : Ablation Studies : Direct-Product Ablation

    # para
    families    = ['S','A']
    # seeds       = list(range(40))
    seeds       = list(range(2))
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    percentages = [0.50, 0.75, 1.00]

    folder      = create_folder()
    file_output = f"{folder}/txt-iso-direct-product-ablation.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"
    data_dp     = f"{folder}/data-dp.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    # data : direct products
    data = torch.load(data_output, weights_only=False)
    dp   = [row[0] for row in data if "x" in row[0]]

    # results
    summary = []
    results_individual = []

    # experiments
    for family in families:

        for config in percentages:

            results = []

            for seed in seeds:

                print(f"Family: {family}, DP Ratio: {config}, Seed: {seed}")

                # data : create DP subset
                selected = set(random.Random(seed).sample(dp, int(len(dp) * config)))
                data_new = [row for row in data if "x" not in row[0] or row[0] in selected]
                torch.save(data_new, data_dp)

                # data : split
                para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
                train_set, valid_set, test_set = data_split_iso_groups(para_split, data_dp)

                for dataset in [train_set, valid_set, test_set]:
                    assert len(set(row[1] for row in dataset)) == 2

                # architecture
                dim_input   = train_set[0][2].x.shape[1]
                experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

                # models (erase)
                shutil.rmtree("folder/models", ignore_errors=True)
                os.makedirs("folder/models", exist_ok=True)

                # GNN
                train_models(experiments, train_set, seed=seed, model_type=model_type)
                gnn_model, results_valid = valid(valid_set)

                # scores
                results_test = test(gnn_model, test_set)

                ba  = results_test["BA"]
                auc = results_test["AUC"]

                results.append((ba, auc))
                results_individual.append({"Family": family, "DP Ratio": config, "Seed": seed, "Valid": results_valid, "Test": results_test})

                print(f"BA = {ba:.4f}, AUC = {auc:.4f}")

            # statistics
            values = np.array(results)
            values = values[np.isfinite(values).all(axis=1)]

            count = len(values)
            mean  = np.mean(values, axis=0) if count else np.full(2, np.nan)
            std   = np.std(values, axis=0, ddof=1) if count > 1 else np.full(2, np.nan)

            low, high = confidence_interval(mean, std, count) if count > 1 else (std, std)

            summary.append({"Family": family, "DP Ratio": config, "Count": count, "Mean": mean, "STD": std, "CI_low": low, "CI_high": high})

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Iso-Controlled Direct-Product Ablation\n")
        f.write(f"families     = {families}\n")
        f.write(f"percentages  = {percentages}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")
        f.write("feature_type = both\n")
        f.write(f"Total groups = {len(data)}\n")
        f.write(f"Total DP     = {len(dp)}\n")

        # validation : individual seeds
        f.write("\n\nVALID (Individual seeds)\n")
        f.write("-" * 120 + "\n")
        f.write(f"{'Family':<8}, {'DP Ratio':<10}, {'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Family']:<8}, {r['DP Ratio']:<10.2f}, {r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test : individual seeds
        f.write("\n\nTEST (Individual seeds)\n")
        f.write("-" * 100 + "\n")
        f.write(f"{'Family':<8}, {'DP Ratio':<10}, {'Seed':<6}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            s = r["Test"]
            f.write(f"{r['Family']:<8}, {r['DP Ratio']:<10.2f}, {r['Seed']:<6}, {s['TP']:<8}, {s['FN']:<8}, {s['TN']:<8}, {s['FP']:<8}, {s['BA']:<8.4f}, {s['AUC']:<8.4f}\n")

        # summary
        f.write("\n\nSUMMARY (Direct-Product Ablation)\n")

        headers = ["Family", "DP Ratio", "N", "BA Mean", "BA STD", "BA CI Low", "BA CI High", "AUC Mean", "AUC STD", "AUC CI Low", "AUC CI High"]
        widths  = [8, 10, 5, 10, 10, 10, 10, 10, 10, 10, 11]
        header  = ", ".join(f"{h:<{w}}" for h, w in zip(headers, widths))

        f.write(header + "\n")
        f.write("-" * len(header) + "\n")

        for r in summary:

            mean = r["Mean"]
            std  = r["STD"]
            low  = r["CI_low"]
            high = r["CI_high"]

            f.write(f"{r['Family']:<8}, {r['DP Ratio']:<10.2f}, {r['Count']:<5}, {mean[0]:<10.4f}, {std[0]:<10.4f}, {low[0]:<10.4f}, {high[0]:<10.4f}, {mean[1]:<10.4f}, {std[1]:<10.4f}, {low[1]:<10.4f}, {high[1]:<11.4f}\n")




 #TODO 

if (0): # Exp 5 : R1 C3 : Iso-Controlled : Generating-Set Robustness

    # para
    families    = ['S'] # ['S', 'A']
    #seeds       = list(range(40))
    seeds       = list(range(2))
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    protocols   = [0, 1]

    folder      = create_folder()
    file_output = f"{folder}/txt-iso-generating-set-robustness.txt"
    data_input  = "data.csv"
    data_P0     = f"{folder}/protocol-0.pt"
    data_P1     = f"{folder}/protocol-1.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_P0, alt=False)
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_P1, alt=True)

    # results
    summary = []
    results_individual = []

    # experiments
    for family in families:

        for config in protocols:

            data_output = f"{folder}/protocol-{config}.pt"
            results = []

            for seed in seeds:

                print(f"Family: {family}, Protocol: {config}, Seed: {seed}")

                # data : split
                para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
                train_set, valid_set, test_set = data_split_iso_groups(para_split, data_output)

                for dataset in [train_set, valid_set, test_set]:
                    assert len(set(row[1] for row in dataset)) == 2

                # architecture
                dim_input   = train_set[0][2].x.shape[1]
                experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

                # models (erase)
                shutil.rmtree("folder/models", ignore_errors=True)
                os.makedirs("folder/models", exist_ok=True)

                # GNN
                train_models(experiments, train_set, seed=seed, model_type=model_type)
                gnn_model, results_valid = valid(valid_set)

                # scores
                results_test = test(gnn_model, test_set)

                ba  = results_test["BA"]
                auc = results_test["AUC"]

                results.append((ba, auc))
                results_individual.append({"Family": family, "Protocol": config, "Seed": seed, "Valid": results_valid, "Test": results_test})

                print(f"BA = {ba:.4f}, AUC = {auc:.4f}")

            # statistics
            values = np.array(results)
            values = values[np.isfinite(values).all(axis=1)]

            count = len(values)
            mean  = np.mean(values, axis=0) if count else np.full(2, np.nan)
            std   = np.std(values, axis=0, ddof=1) if count > 1 else np.full(2, np.nan)

            low, high = confidence_interval(mean, std, count) if count > 1 else (std, std)

            summary.append({"Family": family, "Protocol": config, "Count": count, "Mean": mean, "STD": std, "CI_low": low, "CI_high": high})

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Iso-Controlled Generating-Set Robustness\n")
        f.write(f"families     = {families}\n")
        f.write(f"protocols    = {protocols}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")
        f.write("feature_type = both\n")

        # validation : individual seeds
        f.write("\n\nVALID (Individual seeds)\n")
        f.write("-" * 120 + "\n")
        f.write(f"{'Family':<8}, {'Protocol':<10}, {'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Family']:<8}, {r['Protocol']:<10}, {r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test : individual seeds
        f.write("\n\nTEST (Individual seeds)\n")
        f.write("-" * 100 + "\n")
        f.write(f"{'Family':<8}, {'Protocol':<10}, {'Seed':<6}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            s = r["Test"]
            f.write(f"{r['Family']:<8}, {r['Protocol']:<10}, {r['Seed']:<6}, {s['TP']:<8}, {s['FN']:<8}, {s['TN']:<8}, {s['FP']:<8}, {s['BA']:<8.4f}, {s['AUC']:<8.4f}\n")

        # summary
        f.write("\n\nSUMMARY (Generating-Set Robustness)\n")

        headers = ["Family", "Protocol", "N", "BA Mean", "BA STD", "BA CI Low", "BA CI High", "AUC Mean", "AUC STD", "AUC CI Low", "AUC CI High"]
        widths  = [8, 10, 5, 10, 10, 10, 10, 10, 10, 10, 11]
        header  = ", ".join(f"{h:<{w}}" for h, w in zip(headers, widths))

        f.write(header + "\n")
        f.write("-" * len(header) + "\n")

        for r in summary:

            mean = r["Mean"]
            std  = r["STD"]
            low  = r["CI_low"]
            high = r["CI_high"]

            f.write(f"{r['Family']:<8}, {r['Protocol']:<10}, {r['Count']:<5}, {mean[0]:<10.4f}, {std[0]:<10.4f}, {low[0]:<10.4f}, {high[0]:<10.4f}, {mean[1]:<10.4f}, {std[1]:<10.4f}, {low[1]:<10.4f}, {high[1]:<11.4f}\n")

if (0): # Exp 6 : R1 C3 : Iso-Controlled : Influence of Group Order

    # para
    families    = ["S", "A", None]
    # seeds       = list(range(40))
    seeds       = list(range(2))
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    orders      = [60]

    folder      = create_folder()
    file_output = f"{folder}/txt-iso-group-order.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    # results
    summary = []
    results_individual = []

    # experiments
    for family in families:

        for config in orders:

            results = []

            for seed in seeds:

                print(f"Family: {family}, Minimum order: {config}, Seed: {seed}")

                # data : split
                para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
                train_set, valid_set, test_set = data_split_iso_groups(para_split, data_output)

                for dataset in [train_set, valid_set, test_set]:
                    assert len(set(row[1] for row in dataset)) == 2

                # architecture
                dim_input   = train_set[0][2].x.shape[1]
                experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

                # models (erase)
                shutil.rmtree("folder/models", ignore_errors=True)
                os.makedirs("folder/models", exist_ok=True)

                # GNN
                train_models(experiments, train_set, seed=seed, model_type=model_type)
                gnn_model, results_valid = valid(valid_set)

                # test : minimum group order
                test_set = [row for row in test_set if row[2].num_nodes >= config]

                # scores
                results_test = test(gnn_model, test_set)

                ba  = results_test["BA"]
                auc = results_test["AUC"]

                results.append((ba, auc))
                results_individual.append({"Family": family, "Order": config, "Seed": seed, "Test size": len(test_set), "Valid": results_valid, "Test": results_test})

                print(f"BA = {ba:.4f}, AUC = {auc:.4f}")

            # statistics
            values = np.array(results)
            values = values[np.isfinite(values).all(axis=1)]

            count = len(values)
            mean  = np.mean(values, axis=0) if count else np.full(2, np.nan)
            std   = np.std(values, axis=0, ddof=1) if count > 1 else np.full(2, np.nan)

            low, high = confidence_interval(mean, std, count) if count > 1 else (std, std)

            summary.append({"Family": family, "Order": config, "Count": count, "Mean": mean, "STD": std, "CI_low": low, "CI_high": high})

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Iso-Controlled Influence of Group Order\n")
        f.write(f"families     = {families}\n")
        f.write(f"orders       = {orders}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")
        f.write("feature_type = both\n")

        # validation : individual seeds
        f.write("\n\nVALID (Individual seeds)\n")
        f.write("-" * 120 + "\n")
        f.write(f"{'Family':<8}, {'Order':<8}, {'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{str(r['Family']):<8}, {r['Order']:<8}, {r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test : individual seeds
        f.write("\n\nTEST (Individual seeds)\n")
        f.write("-" * 110 + "\n")
        f.write(f"{'Family':<8}, {'Order':<8}, {'Seed':<6}, {'Test size':<10}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")

        for r in results_individual:
            s = r["Test"]
            f.write(f"{str(r['Family']):<8}, {r['Order']:<8}, {r['Seed']:<6}, {r['Test size']:<10}, {s['TP']:<8}, {s['FN']:<8}, {s['TN']:<8}, {s['FP']:<8}, {s['BA']:<8.4f}, {s['AUC']:<8.4f}\n")

        # summary
        f.write("\n\nSUMMARY (Influence of Group Order)\n")

        headers = ["Family", "Order", "N", "BA Mean", "BA STD", "BA CI Low", "BA CI High", "AUC Mean", "AUC STD", "AUC CI Low", "AUC CI High"]
        widths  = [8, 8, 5, 10, 10, 10, 10, 10, 10, 10, 11]
        header  = ", ".join(f"{h:<{w}}" for h, w in zip(headers, widths))

        f.write(header + "\n")
        f.write("-" * len(header) + "\n")

        for r in summary:

            mean = r["Mean"]
            std  = r["STD"]
            low  = r["CI_low"]
            high = r["CI_high"]

            f.write(f"{str(r['Family']):<8}, {r['Order']:<8}, {r['Count']:<5}, {mean[0]:<10.4f}, {std[0]:<10.4f}, {low[0]:<10.4f}, {high[0]:<10.4f}, {mean[1]:<10.4f}, {std[1]:<10.4f}, {low[1]:<10.4f}, {high[1]:<11.4f}\n")

if (0): # Exp 7 : R1 C3 : Iso-Controlled : Multi-Seed Evaluation : Model Comparison

    # para
    # configs     = ['S', 'A', 'SL2', 'PSL2']
    configs     = ['SL2', 'PSL2']
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    # seeds       = list(range(40))
    seeds       = list(range(2))
    models      = ["GNN", "LR", "DT", "RF", "LR_ext", "RF_ext", "GB_ext"]

    folder      = create_folder()
    file_output = f"{folder}/txt-iso-model-comparison.txt"
    file_raw    = f"{folder}/raw-results.npy"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    # results
    summary = []
    raw_results = []
    results_individual = []

    # experiments
    for family in configs:

        results = []
        sizes = []

        for seed in seeds:

            print(f"Family: {family}, Seed: {seed}")

            # data : split
            para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
            train_set, valid_set, test_set = data_split_iso_groups(para_split, data_output)

            for dataset in [train_set, valid_set, test_set]:
                assert len(set(row[1] for row in dataset)) == 2

            # models (erase)
            shutil.rmtree("folder/models", ignore_errors=True)
            os.makedirs("folder/models", exist_ok=True)

            # GNN
            train_models(experiments, train_set, seed=seed, model_type=model_type)
            gnn_model, results_valid = valid(valid_set)

            # scores (GNN)
            auc_gnn, cm = scores_gnn(gnn_model, test_set)
            tn, fp, fn, tp = cm.ravel()
            ba_gnn = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

            results_test = []
            results_test.append(("GNN", tp, fn, tn, fp, ba_gnn, auc_gnn))

            # baselines : basic
            X_train_lr, y_train = lr_features(train_set, log_order=True)
            lr_model = LogisticRegression(max_iter=1000)
            lr_model.fit(X_train_lr, y_train)

            X_train, y_train = lr_features(train_set)

            dt_model = DecisionTreeClassifier(max_depth=3, random_state=seed)
            dt_model.fit(X_train, y_train)

            rf_model = RandomForestClassifier(n_estimators=100, random_state=seed)
            rf_model.fit(X_train, y_train)

            # scores : basic
            X_lr, y = lr_features(test_set, log_order=True)
            X, _ = lr_features(test_set)

            pred_lr = lr_model.predict(X_lr)
            prob_lr = lr_model.predict_proba(X_lr)[:, 1]
            ba_lr   = balanced_accuracy_score(y, pred_lr)
            auc_lr  = roc_auc_score(y, prob_lr)

            pred_dt = dt_model.predict(X)
            prob_dt = dt_model.predict_proba(X)[:, 1]
            ba_dt   = balanced_accuracy_score(y, pred_dt)
            auc_dt  = roc_auc_score(y, prob_dt)

            pred_rf = rf_model.predict(X)
            prob_rf = rf_model.predict_proba(X)[:, 1]
            ba_rf   = balanced_accuracy_score(y, pred_rf)
            auc_rf  = roc_auc_score(y, prob_rf)

            for name, pred, ba, auc in [("LR", pred_lr, ba_lr, auc_lr), ("DT", pred_dt, ba_dt, auc_dt), ("RF", pred_rf, ba_rf, auc_rf)]:
                tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
                results_test.append((name, tp, fn, tn, fp, ba, auc))

            # baselines : enhanced
            max_diameter     = GroupFeatures.max_diameter([train_set, valid_set, test_set])
            X_train, y_train = GroupFeatures.extract_dataset(train_set, max_diameter)
            X_valid, y_valid = GroupFeatures.extract_dataset(valid_set, max_diameter)
            X_test, y_test   = GroupFeatures.extract_dataset(test_set, max_diameter)

            # LR
            model_LR = make_pipeline(StandardScaler(), LogisticRegression(max_iter=100, random_state=seed))
            model_LR.fit(X_train, y_train)
            pred_LR = model_LR.predict(X_test)
            prob_LR = model_LR.predict_proba(X_test)[:, 1]

            # RF
            model_RF = RandomForestClassifier(n_estimators=100, random_state=seed)
            model_RF.fit(X_train, y_train)
            pred_RF = model_RF.predict(X_test)
            prob_RF = model_RF.predict_proba(X_test)[:, 1]

            # GB
            model_GB = GradientBoostingClassifier(n_estimators=100, random_state=seed)
            model_GB.fit(X_train, y_train)
            pred_GB = model_GB.predict(X_test)
            prob_GB = model_GB.predict_proba(X_test)[:, 1]

            # scores : enhanced
            ba_lr_ext  = balanced_accuracy_score(y_test, pred_LR)
            auc_lr_ext = roc_auc_score(y_test, prob_LR)
            ba_rf_ext  = balanced_accuracy_score(y_test, pred_RF)
            auc_rf_ext = roc_auc_score(y_test, prob_RF)
            ba_gb_ext  = balanced_accuracy_score(y_test, pred_GB)
            auc_gb_ext = roc_auc_score(y_test, prob_GB)

            for name, pred, ba, auc in [("LR_ext", pred_LR, ba_lr_ext, auc_lr_ext), ("RF_ext", pred_RF, ba_rf_ext, auc_rf_ext), ("GB_ext", pred_GB, ba_gb_ext, auc_gb_ext)]:
                tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
                results_test.append((name, tp, fn, tn, fp, ba, auc))

            sizes.append((len(train_set), len(test_set)))
            results.append((ba_gnn, auc_gnn, ba_lr, auc_lr, ba_dt, auc_dt, ba_rf, auc_rf, ba_lr_ext, auc_lr_ext, ba_rf_ext, auc_rf_ext, ba_gb_ext, auc_gb_ext))
            results_individual.append({"Family": family, "Seed": seed, "Train": len(train_set), "Valid size": len(valid_set), "Test size": len(test_set), "Max diameter": max_diameter, "Valid": results_valid, "Test": results_test})

        for seed, row, size in zip(seeds, results, sizes):
            raw_results.append((family, seed, *size, *row))

        # statistics
        mean = np.mean(results, axis=0)
        std  = np.std(results, axis=0, ddof=1)
        ci_low, ci_high = confidence_interval(mean, std, len(results))

        summary.append({"Family": family, "Mean": mean, "STD": std, "CI_low": ci_low, "CI_high": ci_high})

    # save raw results
    np.save(file_raw, np.array(raw_results, dtype=object))

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Iso-Controlled Multi-Seed Model Comparison\n")
        f.write(f"configs      = {configs}\n")
        f.write(f"models       = {models}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")
        f.write("feature_type = both\n")

        # validation
        f.write("\n\nVALID (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Family']:<8}, {r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test
        f.write("\n\nTEST (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Seed':<6}, {'Train':<8}, {'Valid':<8}, {'Test':<8}, {'Max diameter':<14}, {'Model':<10}, {'TP':<6}, {'FN':<6}, {'TN':<6}, {'FP':<6}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:
            for name, tp, fn, tn, fp, ba, auc in r["Test"]:
                f.write(f"{r['Family']:<8}, {r['Seed']:<6}, {r['Train']:<8}, {r['Valid size']:<8}, {r['Test size']:<8}, {r['Max diameter']:<14}, {name:<10}, {tp:<6}, {fn:<6}, {tn:<6}, {fp:<6}, {ba:<10.4f}, {auc:<10.4f}\n")

        # summary
        f.write("\n\nSUMMARY (Model Comparison)\n")
        f.write(f"{'Family':<8}, {'Subset':<12}, {'Model':<10}, {'BA (Mean +- STD)':<20}, {'BA (95% CI)':<22}, {'AUC (Mean +- STD)':<20}, {'AUC (95% CI)':<22}\n")

        for r in summary:

            mean    = r["Mean"]
            std     = r["STD"]
            ci_low  = r["CI_low"]
            ci_high = r["CI_high"]

            for i, name in enumerate(models):

                j = 2 * i

                ba_stats  = f"{mean[j]:.4f} +- {std[j]:.4f}"
                ba_ci     = f"[{ci_low[j]:.4f} - {ci_high[j]:.4f}]"
                auc_stats = f"{mean[j+1]:.4f} +- {std[j+1]:.4f}"
                auc_ci    = f"[{ci_low[j+1]:.4f} - {ci_high[j+1]:.4f}]"

                f.write(f"{r['Family']:<8}, {'Combined':<12}, {name:<10}, {ba_stats:<20}, {ba_ci:<22}, {auc_stats:<20}, {auc_ci:<22}\n")

if (0): # Exp 8 : R1 C3 : Iso-Controlled : Multi-Seed Evaluation : Test Subset Evaluation

    # para
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    # seedsGNN    = list(range(40))
    seedsGNN    = list(range(2))
    # configs     = ["S", "A", "SL2", "PSL2"]
    configs     = ["SL2", "PSL2"]
    metrics     = ["BA", "AUC", "TN", "FP", "FN", "TP", "Solvable recall", "Non-solvable recall"]

    folder      = create_folder()
    file_output = f"{folder}/txt-iso-test-subsets.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    # metrics
    def get_metrics(auc, cm):

        tn, fp, fn, tp = cm.ravel()
        recall_solvable     = tp / (tp + fn) if (tp + fn) else np.nan
        recall_non_solvable = tn / (tn + fp) if (tn + fp) else np.nan
        ba = 0.5 * (recall_solvable + recall_non_solvable)

        return [ba, auc, tn, fp, fn, tp, recall_solvable, recall_non_solvable]

    # results
    summary = []
    results_individual = []

    # experiments
    for reserved_family in configs:

        results_combined     = []
        results_reserved     = []
        results_non_reserved = []

        for seed in seedsGNN:

            print(f"Family: {reserved_family}, Seed: {seed}")

            # data : split
            para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": reserved_family}
            train_set, valid_set, test_set = data_split_iso_groups(para_split, data_output)

            # test subsets
            test_reserved     = [item for item in test_set if any(re.fullmatch(rf"{reserved_family}_?\d+", part) for part in item[0].split("x"))]
            test_non_reserved = [item for item in test_set if not any(re.fullmatch(rf"{reserved_family}_?\d+", part) for part in item[0].split("x"))]

            assert len(test_reserved) + len(test_non_reserved) == len(test_set)
            assert len(test_reserved) > 0 and len(test_non_reserved) > 0

            # models (erase)
            shutil.rmtree("folder/models", ignore_errors=True)
            os.makedirs("folder/models", exist_ok=True)

            # GNN
            train_models(experiments, train_set, seed=seed, model_type=model_type)
            gnn_model, results_valid = valid(valid_set)

            # reserved
            auc_r, cm_r = scores_gnn(gnn_model, test_reserved)
            reserved = get_metrics(auc_r, cm_r)
            results_reserved.append(reserved)

            # non-reserved
            auc_n, cm_n = scores_gnn(gnn_model, test_non_reserved)
            non_reserved = get_metrics(auc_n, cm_n)
            results_non_reserved.append(non_reserved)

            # combined
            gnn_auc, cm_c = scores_gnn(gnn_model, test_set)
            combined = get_metrics(gnn_auc, cm_c)
            results_combined.append(combined)

            assert np.array_equal(cm_c, cm_r + cm_n)

            results_individual.append({"Family": reserved_family, "Seed": seed, "Valid": results_valid, "Combined": combined, "Reserved": reserved, "Non-reserved": non_reserved})

            print(f"GNN BA: {combined[0]:.4f}")

        # arrays
        results_combined     = np.array(results_combined)
        results_reserved     = np.array(results_reserved)
        results_non_reserved = np.array(results_non_reserved)

        # statistics
        results_summary = []

        for j, metric in enumerate(metrics):

            scores = []
            intervals = []

            for arr in [results_combined, results_reserved, results_non_reserved]:

                v = arr[:, j]
                v = v[np.isfinite(v)]

                if len(v) == 0:
                    score = "N/A"
                    ci    = "N/A"

                elif len(v) == 1:
                    score = f"{v[0]:.4f} +- N/A"
                    ci    = "N/A"

                else:
                    mean = np.mean(v)
                    std  = np.std(v, ddof=1)
                    ci_low, ci_high = confidence_interval(mean, std, len(v))

                    score = f"{mean:.4f} +- {std:.4f}"
                    ci    = f"[{ci_low:.4f} - {ci_high:.4f}]"

                scores.append(score)
                intervals.append(ci)

            results_summary.append((metric, scores, intervals))

        summary.append({"Family": reserved_family, "Results": results_summary})

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Iso-Controlled Test Subset Evaluation\n")
        f.write(f"configs      = {configs}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write(f"seeds        = {seedsGNN}\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")
        f.write("feature_type = both\n")

        # validation
        f.write("\n\nVALID (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Family']:<8}, {r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test
        f.write("\n\nTEST (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Seed':<6}, {'Subset':<16}, {'TP':<6}, {'FN':<6}, {'TN':<6}, {'FP':<6}, {'BA':<10}, {'AUC':<10}, {'Solvable recall':<18}, {'Non-solvable recall':<20}\n")

        for r in results_individual:

            for subset in ["Combined", "Reserved", "Non-reserved"]:

                ba, auc, tn, fp, fn, tp, recall_s, recall_n = r[subset]

                f.write(f"{r['Family']:<8}, {r['Seed']:<6}, {subset:<16}, {tp:<6}, {fn:<6}, {tn:<6}, {fp:<6}, {ba:<10.4f}, {auc:<10.4f}, {recall_s:<18.4f}, {recall_n:<20.4f}\n")

        # summary
        f.write("\n\nSUMMARY (Test Subset Evaluation)\n")

        for r in summary:

            f.write(f"\n{r['Family']}-reserved ({len(seedsGNN)} seeds)\n")
            f.write(f"{'Metric':32}, {'Combined':24}, {'Reserved':24}, {'Non-reserved':24}\n")

            for metric, scores, intervals in r["Results"]:

                f.write(f"{metric + ' (Mean +- STD)':32}, " + ", ".join(f"{x:24}" for x in scores) + "\n")
                f.write(f"{metric + ' (95% CI)':32}, " + ", ".join(f"{x:24}" for x in intervals) + "\n")

if (0): # Exp 9 : R1 C3 : Iso-Controlled : Multi-Seed Evaluation : Statistical Significance

    
    # para
    # configs     = ['S', 'A', 'SL2', 'PSL2']
    configs     = ['SL2', 'PSL2']
    models      = ['LR', 'DT', 'RF']
    # seeds       = list(range(40))
    seeds       = list(range(2))
    model_type  = GroupGCN
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    alpha       = 0.05

    folder      = create_folder()
    file_output = f"{folder}/txt-iso-statistical-significance.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=2000, feature_type="both", input_file=data_input, output_file=data_output, alt=False)

    # results
    summary = []
    results_individual = []

    # experiments
    for family in configs:

        results = []
        ratios  = []

        for seed in seeds:

            print(f"Family: {family}, Seed: {seed}")

            # data : split
            para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
            train_set, valid_set, test_set = data_split_iso_groups(para_split, data_output)

            for dataset in [train_set, valid_set, test_set]:
                assert len(set(row[1] for row in dataset)) == 2

            # models (erase)
            shutil.rmtree("folder/models", ignore_errors=True)
            os.makedirs("folder/models", exist_ok=True)

            # GNN
            train_models(experiments, train_set, seed=seed, model_type=model_type)
            gnn_model, results_valid = valid(valid_set)

            # scores : GNN
            auc_gnn, cm = scores_gnn(gnn_model, test_set)
            tn, fp, fn, tp = cm.ravel()
            ba_gnn = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

            # LR
            X_train_lr, y_train = lr_features(train_set, log_order=True)
            lr_model = LogisticRegression(max_iter=1000)
            lr_model.fit(X_train_lr, y_train)

            # DT and RF
            X_train, y_train = lr_features(train_set)

            dt_model = DecisionTreeClassifier(max_depth=3, random_state=seed)
            rf_model = RandomForestClassifier(n_estimators=100, random_state=seed)

            dt_model.fit(X_train, y_train)
            rf_model.fit(X_train, y_train)

            # scores
            X_lr, y = lr_features(test_set, log_order=True)
            X, _    = lr_features(test_set)

            ba_lr = balanced_accuracy_score(y, lr_model.predict(X_lr))
            ba_dt = balanced_accuracy_score(y, dt_model.predict(X))
            ba_rf = balanced_accuracy_score(y, rf_model.predict(X))

            results.append((ba_gnn, ba_lr, ba_dt, ba_rf))
            ratios.append(len(test_set) / (len(train_set) + len(valid_set)))
            results_individual.append({"Family": family, "Seed": seed, "Train": len(train_set), "Valid size": len(valid_set), "Test size": len(test_set), "Valid": results_valid, "BA_GNN": ba_gnn, "BA_LR": ba_lr, "BA_DT": ba_dt, "BA_RF": ba_rf})

        # statistical tests
        scores = np.asarray(results, dtype=float)
        n      = len(scores)
        df     = n - 1
        ratio  = np.mean(ratios)
        stats  = []

        assert n == len(seeds)
        assert np.all(np.isfinite(scores))

        for i, model in enumerate(models):

            diff = scores[:, 0] - scores[:, i + 1]
            mean = np.mean(diff)
            std  = np.std(diff, ddof=1)
            se   = std * np.sqrt(1 / n + ratio)

            if se > 0:
                t_stat = mean / se
                p      = t.sf(t_stat, df)

            else:
                t_stat = np.nan
                p      = 1.0

            critical = t.ppf(1 - alpha / 2, df)
            ci_low   = mean - critical * se if se > 0 else np.nan
            ci_high  = mean + critical * se if se > 0 else np.nan

            stats.append((model, mean, std, ci_low, ci_high, t_stat, p))

        # Holm correction (within family)
        p_values = np.array([r[-1] for r in stats])
        order    = np.argsort(p_values)
        m        = len(p_values)
        adjusted = np.empty(m)
        p_holm   = (m - np.arange(m)) * p_values[order]
        p_holm   = np.minimum(np.maximum.accumulate(p_holm), 1.0)

        adjusted[order] = p_holm

        summary.append({"Family": family, "Ratio": ratio, "Stats": stats, "Adjusted": adjusted})

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Statistical Significance (ISO Splits)\n")
        f.write(f"configs      = {configs}\n")
        f.write(f"models       = {models}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write(f"alpha        = {alpha}\n")
        f.write("Metric       = BA\n")
        f.write("Test         = One-sided corrected resampled paired t-test\n")
        f.write("Correction   = Holm (within each setting)\n")
        f.write("seed_weights = seed_split\n")
        f.write("R            = 2000\n")
        f.write("feature_type = both\n")

        # validation
        f.write("\n\nVALID (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:
            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Family']:<8}, {r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test
        f.write("\n\nTEST (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Seed':<6}, {'Train':<8}, {'Valid':<8}, {'Test':<8}, {'BA_GNN':<16}, {'BA_LR':<16}, {'BA_DT':<16}, {'BA_RF':<16}\n")

        for r in results_individual:
            f.write(f"{r['Family']:<8}, {r['Seed']:<6}, {r['Train']:<8}, {r['Valid size']:<8}, {r['Test size']:<8}, {r['BA_GNN']:<16.12f}, {r['BA_LR']:<16.12f}, {r['BA_DT']:<16.12f}, {r['BA_RF']:<16.12f}\n")

        # summary
        f.write("\n\nSUMMARY (Statistical Significance)\n")

        for r in summary:

            f.write(f"\nFamily = {r['Family']}\n")
            f.write(f"Ratio  = {r['Ratio']:.4f}\n")
            f.write(f"{'Comparison':<14}, {'Mean_diff':<10}, {'STD':<10}, {'95% CI':<22}, {'t':<10}, {'p':<14}, {'p_Holm':<14}, Significant\n")

            for row, p_adj in zip(r["Stats"], r["Adjusted"]):

                model, mean, std, ci_low, ci_high, t_stat, p = row

                significant = "Yes" if p_adj < alpha else "No"
                comparison  = "GNN vs " + model
                ci          = f"[{ci_low:.4f}, {ci_high:.4f}]"

                f.write(f"{comparison:<14}, {mean:<10.4f}, {std:<10.4f}, {ci:<22}, {t_stat:<10.4f}, {p:<14.6e}, {p_adj:<14.6e}, {significant}\n")


# ---------------------------------------------------------
if (0): # Ex-1 : C2 : Diameter-Matched Evaluation and Growth-Series Analysis : Diameter and Growth-Series Analysis

    # para
    R = 2000
    feature_type = "both"

    folder      = create_folder()
    file_output = f"{folder}/txt-diameter-growth-series.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"
    data_matched = f"{folder}/data-matched.pt"
    file_growth  = f"{folder}/growth-series.csv"
    file_generators = f"{folder}/txt-generators.txt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_output, alt=False)

        dataset = [(g, y, C2_clean(d)) for g, y, d in torch.load(data_output, weights_only=False)]
        torch.save(dataset, data_output)

    # data : matched dataset construction
    pairs = []
    cache = {}

    targets = [r for r in dataset if r[1] == 0 and re.fullmatch(r'C\d+x(?:A5|A6|S5)', r[0])]

    for name, label, data in targets:

        n = int(name.split('x')[0][1:])
        order, degree, diameter = C2_key(data)

        h = order // n
        assert order == n * {'A5': 60, 'A6': 360, 'S5': 120}[name.split('x')[1]]

        k = degree - len({1 % n, (-1) % n} - {0})
        d = diameter - n // 2

        key = (h, k, d)

        if key not in cache:

            cache[key] = None

            for kind in ['C', 'D']:

                base = C2_base(h, kind, k, d)

                if base is not None:
                    cache[key] = (kind, base)
                    break

        if cache[key] is None:
            continue

        kind, base = cache[key]
        control = C2_product(n, base)

        assert C2_key(control) == C2_key(data)

        control_name = f'C{n}x{kind}{h if kind == "C" else h // 2}'

        pairs.append(((name, 0, data), (control_name, 1, control)))

    torch.save(pairs, data_matched)

    matched = [r for pair in pairs for r in pair]

    # diameter analysis
    results_diameter = []

    for subset, rows in [('All', dataset), ('Direct products', [r for r in dataset if 'x' in r[0]]), ('Matched', matched)]:

        for label in [0, 1]:

            diam = np.array([C2_key(d)[2] for g, y, d in rows if y == label])

            results_diameter.append((subset, label, len(diam), diam.mean(), diam.std(ddof=1), np.median(diam), diam.min(), diam.max()))

    # normalized growth series
    max_d = max(C2_key(d)[2] for _, _, d in dataset)

    growth = []

    for g, y, d in dataset:

        p = np.bincount(d.x[:, 1].long().numpy(), minlength=max_d + 1) / d.num_nodes

        growth.append(p)

    growth = np.array(growth)

    # class-average growth series
    results_growth = []

    for subset in ['All', 'Direct products']:

        means = [growth[[i for i, (g, y, d) in enumerate(dataset) if y == label and (subset == 'All' or 'x' in g)]].mean(axis=0) for label in [0, 1]]

        for k in range(max_d + 1):

            results_growth.append((subset, k, means[0][k], means[1][k]))

    # save growth series
    pd.DataFrame(growth, index=[g for g, _, _ in dataset]).to_csv(file_growth, float_format='%.8f')

    # save generating sets
    with open(file_generators, "w") as f:

        for key, value in cache.items():

            f.write(f'{key}: {None if value is None else (value[0], value[1][3])}\n')

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Diameter and Growth-Series Analysis\n")
        f.write(f"R            = {R}\n")
        f.write(f"feature_type = {feature_type}\n")
        f.write(f"Total groups = {len(dataset)}\n")
        f.write(f"Targets      = {len(targets)}\n")
        f.write(f"Matched      = {len(pairs)} / {len(targets)}\n")
        f.write(f"Max diameter = {max_d}\n")

        # diameter
        f.write("\n\nDIAMETER ANALYSIS\n")
        f.write("-" * 120 + "\n")
        f.write(f"{'Subset':<16}, {'Class':<10}, {'N':<6}, {'Diam Mean':<12}, {'Diam STD':<12}, {'Diam Median':<12}, {'Diam Min':<10}, {'Diam Max':<10}\n")

        for subset, label, count, mean, std, median, minimum, maximum in results_diameter:

            f.write(f"{subset:<16}, {label:<10}, {count:<6}, {mean:<12.4f}, {std:<12.4f}, {median:<12.4f}, {minimum:<10}, {maximum:<10}\n")

        # growth series
        f.write("\n\nGROWTH-SERIES ANALYSIS\n")
        f.write("-" * 65 + "\n")
        f.write(f"{'Subset':<16}, {'Distance':<10}, {'Non-solvable':<14}, {'Solvable':<14}\n")

        for subset, distance, non_solvable, solvable in results_growth:

            f.write(f"{subset:<16}, {distance:<10}, {non_solvable:<14.4f}, {solvable:<14.4f}\n")

if (0): # Ex-2 : C2 : Diameter-Matched Evaluation and Growth-Series Analysis : Matched Dataset Construction

    # para
    R = 2000
    feature_type = "both"

    folder          = create_folder()
    file_output     = f"{folder}/txt-matched-dataset-construction.txt"
    data_input      = "data.csv"
    data_output     = f"{folder}/data.pt"
    data_matched    = f"{folder}/data-matched.pt"
    file_generators = f"{folder}/txt-generators.txt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_output, alt=False)

        dataset = [(g, y, C2_clean(d)) for g, y, d in torch.load(data_output, weights_only=False)]
        torch.save(dataset, data_output)

    # data : matched dataset construction
    pairs = []
    cache = {}
    results = []

    targets = [r for r in dataset if r[1] == 0 and re.fullmatch(r'C\d+x(?:A5|A6|S5)', r[0])]

    for name, label, data in targets:

        print(f"Group: {name}")

        n = int(name.split('x')[0][1:])
        order, degree, diameter = C2_key(data)

        h = order // n
        assert order == n * {'A5': 60, 'A6': 360, 'S5': 120}[name.split('x')[1]]

        k = degree - len({1 % n, (-1) % n} - {0})
        d = diameter - n // 2

        key = (h, k, d)

        if key not in cache:

            cache[key] = None

            for kind in ['C', 'D']:

                base = C2_base(h, kind, k, d)

                if base is not None:
                    cache[key] = (kind, base)
                    break

        if cache[key] is None:

            results.append((name, "-", order, degree, diameter, "Unmatched"))
            continue

        kind, base = cache[key]
        control = C2_product(n, base)

        assert C2_key(control) == C2_key(data)

        control_name = f'C{n}x{kind}{h if kind == "C" else h // 2}'

        pairs.append(((name, 0, data), (control_name, 1, control)))
        results.append((name, control_name, order, degree, diameter, "Matched"))

    # save matched dataset
    torch.save(pairs, data_matched)

    # save generating sets
    with open(file_generators, "w") as f:

        for key, value in cache.items():

            f.write(f'{key}: {None if value is None else (value[0], value[1][3])}\n')

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Matched Dataset Construction\n")
        f.write(f"R            = {R}\n")
        f.write(f"feature_type = {feature_type}\n")
        f.write(f"Total groups = {len(dataset)}\n")
        f.write(f"Targets      = {len(targets)}\n")

        # results
        f.write("\n\nMATCHED DATASET CONSTRUCTION\n")
        f.write("-" * 100 + "\n")
        f.write(f"{'Non-solvable':<18}, {'Solvable':<22}, {'Order':<10}, {'Degree':<8}, {'Diameter':<10}, {'Status':<12}\n")

        for name, control_name, order, degree, diameter, status in results:

            f.write(f"{name:<18}, {control_name:<22}, {order:<10}, {degree:<8}, {diameter:<10}, {status:<12}\n")

        # summary
        f.write("\n\nSUMMARY\n")
        f.write(f"Targets   = {len(targets)}\n")
        f.write(f"Matched   = {len(pairs)}\n")
        f.write(f"Unmatched = {len(targets) - len(pairs)}\n")
        f.write(f"Matched   = {len(pairs)} / {len(targets)}\n")

if (0): # Ex-3-ver1 : C2 : Diameter-Matched Evaluation and Growth-Series Analysis : Model Performance on Matched Pairs

    # Parameters
    # seeds = list(range(40))
    seeds = list(range(2))
    R = 2000
    feature_type = 'both'

    # experiments = [((2,32,32),10,0.005),((2,32,32),5,0.005)]
    # experiments = [((2,64,64),100,0.002)]
    # experiments = [((2,64,64),200,0.001)]
    experiments = [((2,32,32),10,0.001)]

    # Files
    folder = create_folder()
    file_data = f"{folder}/data.pt"
    file_matched = f"{folder}/data-matched.pt"
    file_generators = f"{folder}/txt-generators.txt"
    file_output = f"{folder}/txt-results.txt"

    # Data (create)
    if True:

        print("data (create)")

        data_create(R=R, feature_type=feature_type, input_file='data.csv', output_file=file_data)

        dataset = torch.load(file_data, weights_only=False)
        dataset = [(name,label,C2_clean(data)) for name,label,data in dataset]
        torch.save(dataset,file_data)

        # Matched dataset construction
        pairs = []
        cache = {}
        targets = [r for r in dataset if r[1]==0 and re.fullmatch(r'C\d+x(?:A5|A6|S5)',r[0])]

        for name,label,data in targets:

            n = int(name.split('x')[0][1:])
            order,degree,diameter = C2_key(data)
            h = order//n

            assert order == n*{'A5':60,'A6':360,'S5':120}[name.split('x')[1]]

            k = degree - len({1%n,(-1)%n}-{0})
            d = diameter - n//2
            key = (h,k,d)

            if key not in cache:
                cache[key] = None
                for kind in ['C','D']:
                    base = C2_base(h,kind,k,d)
                    if base is not None:
                        cache[key] = (kind,base)
                        break

            if cache[key] is None:
                continue

            kind,base = cache[key]
            control = C2_product(n,base)

            assert C2_key(control)==C2_key(data)

            control_name = f'C{n}x{kind}{h if kind=="C" else h//2}'
            pairs.append(((name,0,data),(control_name,1,control)))

        torch.save(pairs,file_matched)

        with open(file_generators,'w') as f:
            for key,value in cache.items():
                f.write(f'{key}: {None if value is None else (value[0],value[1][3])}\n')

    # Data (load)
    pairs = torch.load(file_matched, weights_only=False)

    # Split by group order: stronger than isomorphism control,
    # and keeps pairs together.
    blocks = {}

    for pair in pairs:
        blocks.setdefault(pair[0][2].num_nodes, []).extend(pair)

    orders = sorted(blocks)

    assert len(orders)>=5, 'Too few distinct matched orders for evaluation'

    models = ['GNN','LR','DT','RF','LR-enh','RF-enh','GB-enh']
    results = {model:[] for model in models}
    results_valid = []
    results_test = []

    # Experiments
    for seed in seeds:

        print(f'C2 : Exp 3 : seed = {seed}')

        # Data (split)
        shuffled = np.random.default_rng(seed).permutation(orders)

        n_test = max(1,round(.3*len(orders)))
        n_valid = max(1,round(.2*len(orders)))

        test_set = [r for o in shuffled[:n_test] for r in blocks[o]]
        valid_set = [r for o in shuffled[n_test:n_test+n_valid] for r in blocks[o]]
        train_set = [r for o in shuffled[n_test+n_valid:] for r in blocks[o]]

        for rows in [train_set,valid_set,test_set]:
            assert {r[1] for r in rows}=={0,1}

        # GNN (train)
        shutil.rmtree("folder/models",ignore_errors=True)
        train_models(experiments,train_set,seed=seed,model_type=GroupGCN)

        # GNN (valid)
        model,valid_rows = valid(valid_set)

        for row in valid_rows:
            results_valid.append((seed,*row))

        # GNN (test)
        auc,cm = scores_gnn(model,test_set)
        tn,fp,fn,tp = cm.ravel()
        ba = .5*(tp/(tp+fn)+tn/(tn+fp))

        results['GNN'].append((ba,auc))
        results_test.append((seed,'GNN',tp,fn,tn,fp,ba,auc))

        # Basic and enhanced baselines. Growth padding learned from training only;
        # retain overflow mass for unseen larger distances.
        max_d = max(C2_key(d)[2] for _,_,d in train_set)

        def features(rows,enhanced,log_order=False):

            X,y = [],[]

            for _,label,data in rows:

                order,degree,diam = C2_key(data)
                row = [np.log(order) if log_order else order,degree]

                if enhanced:
                    p = np.bincount(data.x[:,1].long().cpu().numpy(),minlength=max_d+1)/order
                    row += [float(data.x[:,1].mean()),diam]+p[:max_d+1].tolist()+[p[max_d+1:].sum()]

                X.append(row)
                y.append(label)

            return np.array(X),np.array(y)

        configs = [('LR',False,True,LogisticRegression(max_iter=1000)),
                   ('DT',False,False,DecisionTreeClassifier(max_depth=3,random_state=seed)),
                   ('RF',False,False,RandomForestClassifier(n_estimators=100,random_state=seed)),
                   ('LR-enh',True,False,make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))),
                   ('RF-enh',True,False,RandomForestClassifier(n_estimators=100,random_state=seed)),
                   ('GB-enh',True,False,GradientBoostingClassifier(random_state=seed))]

        for name,enhanced,log_order,model in configs:

            X_train,y_train = features(train_set,enhanced,log_order)
            X_test,y_test = features(test_set,enhanced,log_order)

            model.fit(X_train,y_train)

            ba = balanced_accuracy_score(y_test,model.predict(X_test))
            auc = roc_auc_score(y_test,model.predict_proba(X_test)[:,1])

            results[name].append((ba,auc))

            tn,fp,fn,tp = confusion_matrix(y_test,model.predict(X_test),labels=[0,1]).ravel()
            results_test.append((seed,name,tp,fn,tn,fp,ba,auc))

    # Results (save)
    with open(file_output,'w') as f:

        f.write('OBJ : Diameter-Matched Evaluation and Growth-Series Analysis : Model Performance on Matched Pairs\n\n')
        f.write(f'seeds        : {seeds}\n')
        f.write(f'R            : {R}\n')
        f.write(f'feature_type : {feature_type}\n')
        f.write(f'experiments  : {experiments}\n')
        f.write(f'matched pairs: {len(pairs)}\n')

        # Validation results
        f.write('\nGNN Validation Results\n\n')
        f.write(f"{'Seed':6}, {'Model':15}, {'Architecture':18}, {'Epochs':8}, {'Rate':8}, {'BA':8}, {'AUC':8}\n")

        for seed,name,arch,epochs,rate,ba,auc in results_valid:
            f.write(f'{seed:<6}, {name:15}, {str(arch):18}, {epochs:<8}, {rate:<8.4f}, {ba:<8.4f}, {auc:<8.4f}\n')

        # Test results
        f.write('\nTest Results\n\n')
        f.write(f"{'Seed':6}, {'Model':10}, {'TP':5}, {'FN':5}, {'TN':5}, {'FP':5}, {'BA':8}, {'AUC':8}\n")

        for seed,name,tp,fn,tn,fp,ba,auc in results_test:
            f.write(f'{seed:<6}, {name:10}, {tp:<5}, {fn:<5}, {tn:<5}, {fp:<5}, {ba:<8.4f}, {auc:<8.4f}\n')

        # Summary
        f.write(f'\nMatched Pairs ({len(seeds)} seeds)\n\n')
        f.write(f"{'Model':10}, {'BA Mean':10}, {'BA STD':10}, {'BA CI Low':10}, {'BA CI High':11}, {'AUC Mean':10}, {'AUC STD':10}, {'AUC CI Low':10}, {'AUC CI High':11}\n")

        for name in models:

            values = np.array(results[name])
            mean = values.mean(axis=0)
            std = values.std(axis=0,ddof=1)
            low,high = confidence_interval(mean,std,len(values))

            f.write(f'{name:10}, {mean[0]:<10.4f}, {std[0]:<10.4f}, {low[0]:<10.4f}, {high[0]:<11.4f}, {mean[1]:<10.4f}, {std[1]:<10.4f}, {low[1]:<10.4f}, {high[1]:<11.4f}\n')

if (0): # Ex-3-ver2 : C2 : Diameter-Matched Evaluation and Growth-Series Analysis : Model Performance on Matched Pairs

    # Parameters
    seed = 17
    R = 2000
    feature_type = 'both'

    # experiments = [((2,64,64),100,0.002)]
    # experiments = [((2,64,64),200,0.001)]
    experiments = [((2,64,64),10,0.001)]
    

    # Files
    folder = create_folder()
    file_data = f"{folder}/data.pt"
    file_matched = f"{folder}/data-matched.pt"
    file_generators = f"{folder}/txt-generators.txt"
    file_output = f"{folder}/txt-results.txt"

    # Data (create)
    if True:

        print("data (create)")

        data_create(R=R, feature_type=feature_type, input_file='data.csv', output_file=file_data)

        dataset = torch.load(file_data, weights_only=False)
        dataset = [(name,label,C2_clean(data)) for name,label,data in dataset]
        torch.save(dataset,file_data)

        # Matched dataset construction
        pairs = []
        cache = {}
        targets = [r for r in dataset if r[1]==0 and re.fullmatch(r'C\d+x(?:A5|A6|S5)',r[0])]

        for name,label,data in targets:

            n = int(name.split('x')[0][1:])
            order,degree,diameter = C2_key(data)
            h = order//n

            assert order == n*{'A5':60,'A6':360,'S5':120}[name.split('x')[1]]

            k = degree - len({1%n,(-1)%n}-{0})
            d = diameter - n//2
            key = (h,k,d)

            if key not in cache:
                cache[key] = None
                for kind in ['C','D']:
                    base = C2_base(h,kind,k,d)
                    if base is not None:
                        cache[key] = (kind,base)
                        break

            if cache[key] is None:
                continue

            kind,base = cache[key]
            control = C2_product(n,base)

            assert C2_key(control)==C2_key(data)

            control_name = f'C{n}x{kind}{h if kind=="C" else h//2}'
            pairs.append(((name,0,data),(control_name,1,control)))

        torch.save(pairs,file_matched)

        with open(file_generators,'w') as f:
            for key,value in cache.items():
                f.write(f'{key}: {None if value is None else (value[0],value[1][3])}\n')

    # Data (load)
    pairs = torch.load(file_matched, weights_only=False)

    # Data (split matched pairs)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pairs))

    n_train = int(0.5 * len(pairs))
    n_valid = int(0.2 * len(pairs))

    train_set = [r for i in idx[:n_train] for r in pairs[i]]
    valid_set = [r for i in idx[n_train:n_train+n_valid] for r in pairs[i]]
    test_set  = [r for i in idx[n_train+n_valid:] for r in pairs[i]]

    # GNN (train)
    shutil.rmtree("folder/models",ignore_errors=True)
    train_models(experiments,train_set,seed=seed,model_type=GroupGCN)

    # GNN (valid)
    model,results_valid = valid(valid_set)

    # GNN (test)
    auc,cm = scores_gnn(model,test_set)
    tn,fp,fn,tp = cm.ravel()
    ba = 0.5*(tp/(tp+fn)+tn/(tn+fp))

    results = [('GNN',tp,fn,tn,fp,ba,auc)]

    # Baseline features
    max_d = max(C2_key(d)[2] for _,_,d in train_set)

    def features(rows,enhanced=False,log_order=False):

        X,y = [],[]

        for _,label,data in rows:

            order,degree,diam = C2_key(data)
            row = [np.log(order) if log_order else order,degree]

            if enhanced:

                p = np.bincount(data.x[:,1].long().cpu().numpy(),minlength=max_d+1)/order

                row += [float(data.x[:,1].mean()),diam]
                row += p[:max_d+1].tolist()
                row += [p[max_d+1:].sum()]

            X.append(row)
            y.append(label)

        return np.array(X),np.array(y)

    # Baseline models
    configs = [('LR',False,True,LogisticRegression(max_iter=1000)),
               ('DT',False,False,DecisionTreeClassifier(max_depth=3,random_state=seed)),
               ('RF',False,False,RandomForestClassifier(n_estimators=100,random_state=seed)),
               ('LR-enh',True,False,make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))),
               ('RF-enh',True,False,RandomForestClassifier(n_estimators=100,random_state=seed)),
               ('GB-enh',True,False,GradientBoostingClassifier(random_state=seed))]

    for name,enhanced,log_order,model in configs:

        X_train,y_train = features(train_set,enhanced,log_order)
        X_test,y_test   = features(test_set,enhanced,log_order)

        model.fit(X_train,y_train)

        ba  = balanced_accuracy_score(y_test,model.predict(X_test))
        auc = roc_auc_score(y_test,model.predict_proba(X_test)[:,1])

        tn,fp,fn,tp = confusion_matrix(y_test,model.predict(X_test),labels=[0,1]).ravel()

        results.append((name,tp,fn,tn,fp,ba,auc))

    # Results (save)
    with open(file_output,'w') as f:

        f.write('OBJ : Diameter-Matched Evaluation and Growth-Series Analysis : Model Performance on Matched Pairs\n\n')
        f.write(f'seed         : {seed}\n')
        f.write(f'R            : {R}\n')
        f.write(f'feature_type : {feature_type}\n')
        f.write(f'experiments  : {experiments}\n')
        f.write(f'matched pairs: {len(pairs)}\n')
        f.write(f'train        : {len(train_set)}\n')
        f.write(f'valid        : {len(valid_set)}\n')
        f.write(f'test         : {len(test_set)}\n')

        # Validation results
        f.write('\nGNN Validation Results\n\n')
        f.write(f"{'Model':15}, {'Architecture':18}, {'Epochs':8}, {'Rate':8}, {'BA':8}, {'AUC':8}\n")

        for name,arch,epochs,rate,ba,auc in results_valid:
            f.write(f'{name:15}, {str(arch):18}, {epochs:<8}, {rate:<8.4f}, {ba:<8.4f}, {auc:<8.4f}\n')

        # Test results
        f.write('\nMatched-Pair Evaluation\n\n')
        f.write(f"{'Model':10}, {'TP':5}, {'FN':5}, {'TN':5}, {'FP':5}, {'BA':8}, {'AUC':8}\n")

        for name,tp,fn,tn,fp,ba,auc in results:
            f.write(f'{name:10}, {tp:<5}, {fn:<5}, {tn:<5}, {fp:<5}, {ba:<8.4f}, {auc:<8.4f}\n')

if (0): # Ex-3-ver3 : Diameter-Matched Evaluation and Growth-Series Analysis : Validation-Based Model Selection

    # Parameters
    # seeds = list(range(40))
    seeds = list(range(2))
    R = 2000
    feature_type = 'both'

    experiments = [
        ((2, 32, 32), 5, 0.005),
        # ((2, 32, 32), 10, 0.005),
        # ((2, 64, 64), 100, 0.002),
        # ((2, 64, 64), 200, 0.001)
    ]

    # Files
    folder = create_folder()
    file_data = f"{folder}/data.pt"
    file_matched = f"{folder}/data-matched.pt"
    file_generators = f"{folder}/txt-generators.txt"
    file_output = f"{folder}/txt-results.txt"

    # Data (create)
    if True:

        print("data (create)")

        data_create(R=R, feature_type=feature_type, input_file='data.csv', output_file=file_data)

        dataset = torch.load(file_data, weights_only=False)
        dataset = [(name,label,C2_clean(data)) for name,label,data in dataset]
        torch.save(dataset,file_data)

        # Matched dataset construction
        pairs = []
        cache = {}
        targets = [r for r in dataset if r[1]==0 and re.fullmatch(r'C\d+x(?:A5|A6|S5)',r[0])]

        for name,label,data in targets:

            n = int(name.split('x')[0][1:])
            order,degree,diameter = C2_key(data)
            h = order//n

            assert order == n*{'A5':60,'A6':360,'S5':120}[name.split('x')[1]]

            k = degree - len({1%n,(-1)%n}-{0})
            d = diameter - n//2
            key = (h,k,d)

            if key not in cache:
                cache[key] = None
                for kind in ['C','D']:
                    base = C2_base(h,kind,k,d)
                    if base is not None:
                        cache[key] = (kind,base)
                        break

            if cache[key] is None:
                continue

            kind,base = cache[key]
            control = C2_product(n,base)

            assert C2_key(control)==C2_key(data)

            control_name = f'C{n}x{kind}{h if kind=="C" else h//2}'
            pairs.append(((name,0,data),(control_name,1,control)))

        torch.save(pairs,file_matched)

        with open(file_generators,'w') as f:
            for key,value in cache.items():
                f.write(f'{key}: {None if value is None else (value[0],value[1][3])}\n')

    # Data (load)
    pairs = torch.load(file_matched, weights_only=False)

    # Split by group order
    blocks = {}

    for pair in pairs:
        blocks.setdefault(pair[0][2].num_nodes, []).extend(pair)

    orders = sorted(blocks)

    assert len(orders) >= 5, 'Too few distinct matched orders for evaluation'

    # Models
    models = ['GNN', 'LR', 'DT', 'RF', 'LR-enh', 'RF-enh', 'GB-enh']
    results = {model: [] for model in models}
    selected = []

    results_valid = []
    results_test = []
    results_raw = []

    # Experiments
    for seed in seeds:

        print(f'C2 : Exp 3-ver3 : seed = {seed}')

        # Data (split)
        shuffled = np.random.default_rng(seed).permutation(orders)

        n_test  = max(1, round(0.3 * len(orders)))
        n_valid = max(1, round(0.2 * len(orders)))

        test_set  = [r for o in shuffled[:n_test] for r in blocks[o]]
        valid_set = [r for o in shuffled[n_test:n_test+n_valid] for r in blocks[o]]
        train_set = [r for o in shuffled[n_test+n_valid:] for r in blocks[o]]

        for rows in [train_set, valid_set, test_set]:
            assert {r[1] for r in rows} == {0, 1}

        # GNN (train)
        shutil.rmtree("folder/models",ignore_errors=True)
        train_models(experiments, train_set, seed=seed, model_type=GroupGCN)

        # GNN (valid)
        model, valid_rows = valid(valid_set)

        for row in valid_rows:
            results_valid.append((seed,*row))

        arch   = (model.input_dim, model.hidden_dim, model.gnn_output_dim)
        epochs = model.epochs
        rate   = model.rate

        selected.append((arch, epochs, rate))

        # GNN (test)
        auc, cm = scores_gnn(model, test_set)
        tn, fp, fn, tp = cm.ravel()
        ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

        results['GNN'].append((ba, auc))
        results_test.append((seed,'GNN',tp,fn,tn,fp,ba,auc))

        # Basic and enhanced structural features
        max_d = max(C2_key(d)[2] for _, _, d in train_set)

        def features(rows, enhanced, log_order=False):

            X, y = [], []

            for _, label, data in rows:

                order, degree, diam = C2_key(data)
                row = [np.log(order) if log_order else order, degree]

                if enhanced:

                    p = np.bincount(data.x[:, 1].long().cpu().numpy(), minlength=max_d+1) / order

                    row += [float(data.x[:, 1].mean()), diam] + p[:max_d+1].tolist() + [p[max_d+1:].sum()]

                X.append(row)
                y.append(label)

            return np.array(X), np.array(y)

        # Baseline models
        configs = [
            ('LR', False, True, LogisticRegression(max_iter=1000)),
            ('DT', False, False, DecisionTreeClassifier(max_depth=3, random_state=seed)),
            ('RF', False, False, RandomForestClassifier(n_estimators=100, random_state=seed)),
            ('LR-enh', True, False, make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
            ('RF-enh', True, False, RandomForestClassifier(n_estimators=100, random_state=seed)),
            ('GB-enh', True, False, GradientBoostingClassifier(random_state=seed))
        ]

        for name, enhanced, log_order, model in configs:

            X_train, y_train = features(train_set, enhanced, log_order)
            X_test, y_test   = features(test_set, enhanced, log_order)

            model.fit(X_train, y_train)

            ba  = balanced_accuracy_score(y_test, model.predict(X_test))
            auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

            results[name].append((ba, auc))

            tn,fp,fn,tp = confusion_matrix(y_test,model.predict(X_test),labels=[0,1]).ravel()
            results_test.append((seed,name,tp,fn,tn,fp,ba,auc))

        # Results (current seed)
        values = [results[name][-1][0] for name in models]
        values += [results[name][-1][1] for name in models]

        results_raw.append((seed,values,arch,epochs,rate))

        line = f'{seed:<8}, '
        line += ', '.join(f'{v:<12.4f}' for v in values)
        line += f', {str(arch):<18}, {epochs:<8}, {rate:<8}'

        print(line)

    # Results (save)
    with open(file_output,'w') as f:

        f.write('OBJ : Diameter-Matched Evaluation and Growth-Series Analysis : Validation-Based Model Selection\n\n')
        f.write(f'seeds        : {seeds}\n')
        f.write(f'R            : {R}\n')
        f.write(f'feature_type : {feature_type}\n')
        f.write(f'experiments  : {experiments}\n')
        f.write(f'matched pairs: {len(pairs)}\n')

        # Validation results
        f.write('\nGNN Validation Results\n\n')
        f.write(f"{'Seed':6}, {'Model':15}, {'Architecture':18}, {'Epochs':8}, {'Rate':8}, {'BA':8}, {'AUC':8}\n")

        for seed,name,arch,epochs,rate,ba,auc in results_valid:
            f.write(f'{seed:<6}, {name:15}, {str(arch):18}, {epochs:<8}, {rate:<8.4f}, {ba:<8.4f}, {auc:<8.4f}\n')

        # Test results
        f.write('\nTest Results\n\n')
        f.write(f"{'Seed':6}, {'Model':10}, {'TP':5}, {'FN':5}, {'TN':5}, {'FP':5}, {'BA':8}, {'AUC':8}\n")

        for seed,name,tp,fn,tn,fp,ba,auc in results_test:
            f.write(f'{seed:<6}, {name:10}, {tp:<5}, {fn:<5}, {tn:<5}, {fp:<5}, {ba:<8.4f}, {auc:<8.4f}\n')

        # Results per seed
        f.write(f'\nC2 : Exp 3-ver3 : Matched Pairs ({len(seeds)} seeds)\n')
        f.write('Validation-Based Model Selection\n\n')

        headers = [f'{metric}_{name}' for metric in ['BA','AUC'] for name in models]

        f.write(f"{'Seed':<8}, ")
        f.write(', '.join(f'{h:<12}' for h in headers))
        f.write(f", {'Architecture':<18}, {'Epochs':<8}, {'Rate':<8}\n")

        for seed,values,arch,epochs,rate in results_raw:

            line = f'{seed:<8}, '
            line += ', '.join(f'{v:<12.4f}' for v in values)
            line += f', {str(arch):<18}, {epochs:<8}, {rate:<8}'

            f.write(line + '\n')

        # Summary
        f.write('\nSummary : Mean, STD and 95% CI\n\n')

        f.write(f"{'Model':10}, {'BA Mean':10}, {'BA STD':10}, {'BA CI Low':10}, {'BA CI High':11}, {'AUC Mean':10}, {'AUC STD':10}, {'AUC CI Low':10}, {'AUC CI High':11}\n")

        for name in models:

            values = np.array(results[name])
            mean   = values.mean(axis=0)
            std    = values.std(axis=0, ddof=1)

            low, high = confidence_interval(mean, std, len(values))

            f.write(f'{name:10}, {mean[0]:<10.4f}, {std[0]:<10.4f}, {low[0]:<10.4f}, {high[0]:<11.4f}, {mean[1]:<10.4f}, {std[1]:<10.4f}, {low[1]:<10.4f}, {high[1]:<11.4f}\n')

        # GNN : selected configurations
        f.write('\nGNN : Validation-Based Configuration Selection\n\n')

        f.write(f"{'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'Count':<10}\n")

        for arch, epochs, rate in experiments:

            count = selected.count((arch, epochs, rate))

            f.write(f'{str(arch):<18}, {epochs:<10}, {rate:<10}, {count:<10}\n')

if (0): # Ex-3-ver3 : Summary of all 40 seeds

    # Parameters
    # seeds = list(range(40))
    seeds = list(range(2))
    R = 2000
    feature_type = 'both'

    experiments = [
        ((2, 32, 32), 5, 0.005),
        # ((2, 32, 32), 10, 0.005),
        # ((2, 64, 64), 100, 0.002),
        # ((2, 64, 64), 200, 0.001)
    ]

    # Files
    folder = create_folder()
    file_data = f"{folder}/data.pt"
    file_matched = f"{folder}/data-matched.pt"
    file_generators = f"{folder}/txt-generators.txt"
    file_output = f"{folder}/txt-summary-{len(seeds)}.txt"

    # Data (create)
    if True:

        print("data (create)")

        data_create(R=R, feature_type=feature_type, input_file='data.csv', output_file=file_data)

        dataset = torch.load(file_data, weights_only=False)
        dataset = [(name,label,C2_clean(data)) for name,label,data in dataset]
        torch.save(dataset,file_data)

        # Matched dataset construction
        pairs = []
        cache = {}
        targets = [r for r in dataset if r[1]==0 and re.fullmatch(r'C\d+x(?:A5|A6|S5)',r[0])]

        for name,label,data in targets:

            n = int(name.split('x')[0][1:])
            order,degree,diameter = C2_key(data)
            h = order//n

            assert order == n*{'A5':60,'A6':360,'S5':120}[name.split('x')[1]]

            k = degree - len({1%n,(-1)%n}-{0})
            d = diameter - n//2
            key = (h,k,d)

            if key not in cache:
                cache[key] = None
                for kind in ['C','D']:
                    base = C2_base(h,kind,k,d)
                    if base is not None:
                        cache[key] = (kind,base)
                        break

            if cache[key] is None:
                continue

            kind,base = cache[key]
            control = C2_product(n,base)

            assert C2_key(control)==C2_key(data)

            control_name = f'C{n}x{kind}{h if kind=="C" else h//2}'
            pairs.append(((name,0,data),(control_name,1,control)))

        torch.save(pairs,file_matched)

        with open(file_generators,'w') as f:
            for key,value in cache.items():
                f.write(f'{key}: {None if value is None else (value[0],value[1][3])}\n')

    # Data (load)
    pairs = torch.load(file_matched, weights_only=False)

    # Split by group order
    blocks = {}

    for pair in pairs:
        blocks.setdefault(pair[0][2].num_nodes, []).extend(pair)

    orders = sorted(blocks)

    assert len(orders) >= 5, 'Too few distinct matched orders for evaluation'

    # Models
    models = ['GNN', 'LR', 'DT', 'RF', 'LR-enh', 'RF-enh', 'GB-enh']
    rows = []
    selected = []
    results_valid = []
    results_test = []

    # Experiments
    for seed in seeds:

        print(f'C2 : Exp 3-ver3 : seed = {seed}')

        # Data (split)
        shuffled = np.random.default_rng(seed).permutation(orders)

        n_test  = max(1, round(0.3 * len(orders)))
        n_valid = max(1, round(0.2 * len(orders)))

        test_set  = [r for o in shuffled[:n_test] for r in blocks[o]]
        valid_set = [r for o in shuffled[n_test:n_test+n_valid] for r in blocks[o]]
        train_set = [r for o in shuffled[n_test+n_valid:] for r in blocks[o]]

        for rows_split in [train_set, valid_set, test_set]:
            assert {r[1] for r in rows_split} == {0, 1}

        # GNN (train)
        shutil.rmtree("folder/models",ignore_errors=True)
        train_models(experiments, train_set, seed=seed, model_type=GroupGCN)

        # GNN (valid)
        model, valid_rows = valid(valid_set)

        for row in valid_rows:
            results_valid.append((seed,*row))

        arch = (model.input_dim, model.hidden_dim, model.gnn_output_dim)
        epochs = model.epochs
        rate = model.rate

        selected.append((arch, epochs, rate))

        # GNN (test)
        auc, cm = scores_gnn(model, test_set)
        tn, fp, fn, tp = cm.ravel()
        ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

        results = {'GNN': (ba, auc)}
        results_test.append((seed,'GNN',tp,fn,tn,fp,ba,auc))

        # Basic and enhanced structural features
        max_d = max(C2_key(d)[2] for _, _, d in train_set)

        def features(rows, enhanced, log_order=False):

            X, y = [], []

            for _, label, data in rows:

                order, degree, diam = C2_key(data)
                row = [np.log(order) if log_order else order, degree]

                if enhanced:

                    p = np.bincount(data.x[:, 1].long().cpu().numpy(), minlength=max_d+1) / order

                    row += [float(data.x[:, 1].mean()), diam] + p[:max_d+1].tolist() + [p[max_d+1:].sum()]

                X.append(row)
                y.append(label)

            return np.array(X), np.array(y)

        # Baseline models
        configs = [
            ('LR', False, True, LogisticRegression(max_iter=1000)),
            ('DT', False, False, DecisionTreeClassifier(max_depth=3, random_state=seed)),
            ('RF', False, False, RandomForestClassifier(n_estimators=100, random_state=seed)),
            ('LR-enh', True, False, make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
            ('RF-enh', True, False, RandomForestClassifier(n_estimators=100, random_state=seed)),
            ('GB-enh', True, False, GradientBoostingClassifier(random_state=seed))
        ]

        for name, enhanced, log_order, model in configs:

            X_train, y_train = features(train_set, enhanced, log_order)
            X_test, y_test   = features(test_set, enhanced, log_order)

            model.fit(X_train, y_train)

            ba  = balanced_accuracy_score(y_test, model.predict(X_test))
            auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

            results[name] = (ba, auc)

            tn,fp,fn,tp = confusion_matrix(y_test,model.predict(X_test),labels=[0,1]).ravel()
            results_test.append((seed,name,tp,fn,tn,fp,ba,auc))

        # Results (current seed)
        values = [results[name][0] for name in models]
        values += [results[name][1] for name in models]

        # Preserve the original four-decimal input to the summary
        rows.append([float(f'{v:.4f}') for v in values])

        line = f'{seed:<8}, '
        line += ', '.join(f'{v:<12.4f}' for v in values)
        line += f', {str(arch):<18}, {epochs:<8}, {rate:<8}'

        print(line)

    # Statistics
    n = len(seeds)

    assert n >= 2
    assert len(rows) == n
    assert len(selected) == n
    assert sorted(seeds) == list(range(n))

    values = np.array(rows)
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1)

    margin = t.ppf(0.975, n-1) * std / np.sqrt(n)
    low, high = mean - margin, mean + margin

    # Results (save)
    with open(file_output, 'w') as f:

        f.write(f'OBJ : Summary of all {n} seeds\n\n')
        f.write(f'seeds        : {seeds}\n')
        f.write(f'R            : {R}\n')
        f.write(f'feature_type : {feature_type}\n')
        f.write(f'experiments  : {experiments}\n')
        f.write(f'matched pairs: {len(pairs)}\n')

        # Validation results
        f.write('\nGNN Validation Results\n\n')
        f.write(f"{'Seed':6}, {'Model':15}, {'Architecture':18}, {'Epochs':8}, {'Rate':8}, {'BA':8}, {'AUC':8}\n")

        for seed,name,arch,epochs,rate,ba,auc in results_valid:
            f.write(f'{seed:<6}, {name:15}, {str(arch):18}, {epochs:<8}, {rate:<8.4f}, {ba:<8.4f}, {auc:<8.4f}\n')

        # Test results
        f.write('\nTest Results\n\n')
        f.write(f"{'Seed':6}, {'Model':10}, {'TP':5}, {'FN':5}, {'TN':5}, {'FP':5}, {'BA':8}, {'AUC':8}\n")

        for seed,name,tp,fn,tn,fp,ba,auc in results_test:
            f.write(f'{seed:<6}, {name:10}, {tp:<5}, {fn:<5}, {tn:<5}, {fp:<5}, {ba:<8.4f}, {auc:<8.4f}\n')

        # Results per seed
        f.write('\nResults per seed\n\n')

        headers = [f'{metric}_{name}' for metric in ['BA','AUC'] for name in models]

        f.write(f"{'Seed':<8}, ")
        f.write(', '.join(f'{h:<12}' for h in headers))
        f.write(f", {'Architecture':<18}, {'Epochs':<8}, {'Rate':<8}\n")

        for seed,values,config in zip(seeds,rows,selected):

            arch,epochs,rate = config

            line = f'{seed:<8}, '
            line += ', '.join(f'{v:<12.4f}' for v in values)
            line += f', {str(arch):<18}, {epochs:<8}, {rate:<8}'

            f.write(line + '\n')

        # Summary
        f.write(f'\nSummary : {n} seeds\n\n')

        f.write(f"{'Model':10}, {'BA Mean':10}, {'BA STD':10}, {'BA CI Low':10}, {'BA CI High':10}, {'AUC Mean':10}, {'AUC STD':10}, {'AUC CI Low':10}, {'AUC CI High':10}\n")

        for i, model in enumerate(models):

            j = i + len(models)

            line = f'{model:10}, {mean[i]:<10.4f}, {std[i]:<10.4f}, {low[i]:<10.4f}, {high[i]:<10.4f}, {mean[j]:<10.4f}, {std[j]:<10.4f}, {low[j]:<10.4f}, {high[j]:<10.4f}'

            print(line)
            f.write(line + '\n')

        # GNN : configuration selection
        f.write('\nGNN : Configuration Selection\n\n')

        for config, count in Counter(selected).items():

            arch, epochs, rate = config

            line = f'{str(arch):18}, {epochs:<8}, {rate:<8}, {count}'

            print(line)
            f.write(line + '\n')


# -------------------------------------------------------------------------------
if (0): # Ex-2-ver2 : C2 : Common Generating-Set Sampling : Matched Dataset Construction

    # para
    seed         = 17
    trials       = 2000
    R            = 2000
    feature_type = "both"
    controls     = {'A5': 'C60', 'A6': 'D180', 'S5': 'D60'}
    orders_H     = {'A5': 60, 'A6': 360, 'S5': 120}

    folder          = create_folder()
    file_output     = f"{folder}/txt-construction-v2.txt"
    data_input      = "data.csv"
    data_output     = f"{folder}/data.pt"
    data_matched    = f"{folder}/data-matched-v2.pt"
    file_generators = f"{folder}/txt-generators-v2.txt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_output, alt=False)

        dataset = [(g, y, C2_clean(d)) for g, y, d in torch.load(data_output, weights_only=False)]
        torch.save(dataset, data_output)

    rng = random.Random(seed)

    targets = [r for r in dataset if r[1] == 0 and re.fullmatch(r'C\d+x(?:A5|A6|S5)', r[0])]

    def group_spec(name):

        kind, m = name[0], int(name[1:])

        if kind in ('A', 'S'):

            elements = [p for p in permutations(range(m)) if kind == 'S' or sum(p[i] > p[j] for i in range(m) for j in range(i+1, m)) % 2 == 0]

            identity = tuple(range(m))

            def mul(u, v):
                return tuple(u[v[i]] for i in range(m))

            def inv(u):
                return tuple(u.index(i) for i in range(m))

        else:

            elements = [(a, b) for a in range(m) for b in range(1 if kind == 'C' else 2)]

            identity = (0, 0)

            def mul(u, v):
                return ((u[0] + (-1)**u[1] * v[0]) % m, (u[1] + v[1]) % 2)

            def inv(u):
                return ((-(-1)**u[1] * u[0]) % m, u[1])

        singles = [u for u in elements if u != identity and inv(u) == u]
        doubles = [u for u in elements if u != identity and u < inv(u)]

        return elements, identity, mul, inv, singles, doubles

    def feasible(spec, k):

        return {j for j in range(k+1) if j <= len(spec[4]) and (k-j) % 2 == 0 and (k-j)//2 <= len(spec[5])}

    def sample_pool(spec, k, choices):

        elements, identity, mul, inv, singles, doubles = spec

        pool, seen = {}, set()

        for _ in range(trials):

            j = rng.choice(choices)
            gens = rng.sample(singles, j)

            for u in rng.sample(doubles, (k-j)//2):
                gens.extend([u, inv(u)])

            key = tuple(sorted(gens))

            if key in seen:
                continue

            seen.add(key)

            distances = {identity: 0}
            queue = deque([identity])

            while queue:

                u = queue.popleft()

                for g in key:

                    v = mul(u, g)

                    if v not in distances:

                        distances[v] = distances[u] + 1
                        queue.append(v)

            if len(distances) != len(elements):
                continue

            pool.setdefault((j, max(distances.values())), []).append((key, distances))

        return pool, len(seen)

    def make_base(spec, sample):

        gens, distances = sample
        mul = spec[2]

        nodes = sorted(distances)
        index = {u: i for i, u in enumerate(nodes)}
        edges = [(index[u], index[mul(u, g)]) for u in nodes for g in gens]

        return nodes, edges, distances, gens

    # results
    pairs = []
    cache = {}
    results = []
    results_pool = []
    results_generators = []
    results_diameter = []

    # matched dataset construction
    for name, label, data in targets:

        n = int(name.split('x')[0][1:])
        family = name.split('x')[1]
        control = controls[family]

        order, degree, _ = C2_key(data)

        assert order == n * orders_H[family]

        k = degree - len({1 % n, (-1) % n} - {0})

        key = (family, k)

        if key not in cache:

            left, right = group_spec(family), group_spec(control)

            assert len(left[0]) == len(right[0]) == orders_H[family]

            choices = sorted(feasible(left, k) & feasible(right, k))

            if not choices:

                cache[key] = None

            else:

                P, seen_P = sample_pool(left, k, choices)
                Q, seen_Q = sample_pool(right, k, choices)

                common = sorted(P.keys() & Q.keys())

                cache[key] = (left, right, P, Q, common)

                results_pool.append((key, choices, seen_P, seen_Q, sum(map(len, P.values())), sum(map(len, Q.values())), common))

        entry = cache[key]

        if entry is None or not entry[4]:

            results.append((name, "-", order, degree, "-", "Unmatched"))
            continue

        left, right, P, Q, common = entry

        stratum = rng.choice(common)

        base0 = make_base(left, rng.choice(P[stratum]))
        base1 = make_base(right, rng.choice(Q[stratum]))

        d0, d1 = C2_product(n, base0), C2_product(n, base1)

        assert C2_key(d0) == C2_key(d1) == (order, degree, n//2 + stratum[1])

        control_name = f'C{n}x{control}'
        diameter = C2_key(d0)[2]

        pairs.append(((name, 0, d0), (control_name, 1, d1)))
        results.append((name, control_name, order, degree, diameter, "Matched"))
        results_generators.append((name, base0[3], control_name, base1[3]))

        print(f'{name}, {control_name}, {order}, {degree}, {diameter}, Matched')

    # diameter statistics
    for label in [0, 1]:

        diam = np.array([C2_key(pair[label][2])[2] for pair in pairs])

        if len(diam) > 1:

            results_diameter.append((label, len(diam), diam.mean(), diam.std(ddof=1), np.median(diam), diam.min(), diam.max()))

    assert len({pair[0][2].num_nodes for pair in pairs}) >= 5, 'Too few matched orders'

    print(f'Matched = {len(pairs)} / {len(targets)}')

    # save matched dataset
    torch.save(pairs, data_matched)

    # save generating sets
    with open(file_generators, "w") as f:

        for name, gens0, control_name, gens1 in results_generators:

            f.write(f'{name}: {gens0}\n{control_name}: {gens1}\n')

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Common Generating-Set Sampling\n")
        f.write(f"seed         = {seed}\n")
        f.write(f"trials       = {trials}\n")
        f.write(f"R            = {R}\n")
        f.write(f"feature_type = {feature_type}\n")
        f.write(f"controls     = {controls}\n")
        f.write(f"orders_H     = {orders_H}\n")
        f.write(f"Total groups = {len(dataset)}\n")
        f.write(f"Targets      = {len(targets)}\n")

        # sampling pools
        f.write("\n\nSAMPLING POOLS\n")

        for key, choices, seen_P, seen_Q, connected_P, connected_Q, common in results_pool:

            f.write(f'{key}: involution counts={choices}, unique proposals={seen_P}/{seen_Q}, connected={connected_P}/{connected_Q}, common strata={common}\n')

        # matched dataset
        f.write("\n\nMATCHED DATASET CONSTRUCTION\n")
        f.write(f"{'Non-solvable':<18}, {'Solvable':<22}, {'Order':<10}, {'Degree':<8}, {'Diameter':<10}, {'Status':<12}\n")

        for name, control_name, order, degree, diameter, status in results:

            f.write(f"{name:<18}, {control_name:<22}, {order:<10}, {degree:<8}, {diameter:<10}, {status:<12}\n")

        # diameter statistics
        f.write("\n\nDIAMETER STATISTICS\n")
        f.write(f"{'Class':<8}, {'N':<8}, {'Mean':<10}, {'STD':<10}, {'Median':<10}, {'Min':<8}, {'Max':<8}\n")

        for label, N, mean, std, median, minimum, maximum in results_diameter:

            f.write(f"{label:<8}, {N:<8}, {mean:<10.4f}, {std:<10.4f}, {median:<10.4f}, {minimum:<8}, {maximum:<8}\n")

        # summary
        f.write("\n\nSUMMARY\n")
        f.write(f"Targets   = {len(targets)}\n")
        f.write(f"Matched   = {len(pairs)}\n")
        f.write(f"Unmatched = {len(targets) - len(pairs)}\n")
        f.write(f"Matched   = {len(pairs)} / {len(targets)}\n")

if (0): # Ex-3-ver4 : C2 : Matched Dataset : LR-enh Evaluation

    # para
    # seeds        = list(range(40))
    seeds        = list(range(2))
    R            = 2000
    feature_type = "both"

    folder          = create_folder()
    file_output     = f"{folder}/txt-lr-enh-evaluation.txt"
    data_input      = "data.csv"
    data_output     = f"{folder}/data.pt"
    data_matched    = f"{folder}/data-matched.pt"
    file_generators = f"{folder}/txt-generators.txt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_output, alt=False)

        dataset = [(g, y, C2_clean(d)) for g, y, d in torch.load(data_output, weights_only=False)]
        torch.save(dataset, data_output)

        pairs, cache = C2_create_matched(dataset)
        torch.save(pairs, data_matched)

    # split by group order
    blocks = {}

    for pair in pairs:

        blocks.setdefault(pair[0][2].num_nodes, []).extend(pair)

    orders = sorted(blocks)

    assert len(orders) >= 5

    # results
    results = []
    results_individual = []

    # experiments
    for seed in seeds:

        print(f"Seed = {seed}")

        # data : split
        shuffled = np.random.default_rng(seed).permutation(orders)

        n_test  = max(1, round(0.3 * len(orders)))
        n_valid = max(1, round(0.2 * len(orders)))

        test_set  = [r for o in shuffled[:n_test] for r in blocks[o]]
        train_set = [r for o in shuffled[n_test+n_valid:] for r in blocks[o]]

        # features
        max_d = max(C2_key(d)[2] for _, _, d in train_set)

        X_train, y_train = C2_features(train_set, max_d, enhanced=True, log_order=False)
        X_test, y_test   = C2_features(test_set, max_d, enhanced=True, log_order=False)

        # model
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

        model.fit(X_train, y_train)

        # scores
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]

        ba  = balanced_accuracy_score(y_test, pred)
        auc = roc_auc_score(y_test, prob)

        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()

        results.append((ba, auc))
        results_individual.append((seed, len(train_set), len(test_set), max_d, tp, fn, tn, fp, ba, auc))

        print(f'{seed:<8}, {ba:<10.4f}, {auc:<10.4f}')

    # statistics
    values = np.array(results)

    mean = values.mean(axis=0)
    std  = values.std(axis=0, ddof=1)

    low, high = confidence_interval(mean, std, len(values))

    # save generating sets
    with open(file_generators, "w") as f:

        for key, value in cache.items():

            f.write(f'{key}: {None if value is None else (value[0], value[1][3])}\n')

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Matched Dataset : LR-enh Evaluation\n")
        f.write(f"seeds        = {seeds}\n")
        f.write(f"R            = {R}\n")
        f.write(f"feature_type = {feature_type}\n")
        f.write(f"Matched      = {len(pairs)}\n")
        f.write(f"Orders       = {len(orders)}\n")
        f.write("Dataset      = Original matched dataset\n")
        f.write("Splitting    = Order-controlled\n")
        f.write("Model        = StandardScaler + LogisticRegression(max_iter=1000)\n")

        # test
        f.write("\n\nTEST (Individual seeds)\n")
        f.write(f"{'Seed':<8}, {'Train':<8}, {'Test':<8}, {'Max diameter':<14}, {'TP':<6}, {'FN':<6}, {'TN':<6}, {'FP':<6}, {'BA':<10}, {'AUC':<10}\n")

        for seed, n_train, n_test, max_d, tp, fn, tn, fp, ba, auc in results_individual:

            f.write(f"{seed:<8}, {n_train:<8}, {n_test:<8}, {max_d:<14}, {tp:<6}, {fn:<6}, {tn:<6}, {fp:<6}, {ba:<10.4f}, {auc:<10.4f}\n")

        # summary
        f.write("\n\nSUMMARY\n")
        f.write(f"{'Statistic':<12}, {'BA':<10}, {'AUC':<10}\n")
        f.write(f"{'AVG':<12}, {mean[0]:<10.4f}, {mean[1]:<10.4f}\n")
        f.write(f"{'STD':<12}, {std[0]:<10.4f}, {std[1]:<10.4f}\n")
        f.write(f"{'CI Low':<12}, {low[0]:<10.4f}, {low[1]:<10.4f}\n")
        f.write(f"{'CI High':<12}, {high[0]:<10.4f}, {high[1]:<10.4f}\n")

if (0): # Ex-4 : C2 : Growth-Series Coefficient Analysis

    # para
    # seeds        = list(range(40))
    seeds        = list(range(2))
    R            = 2000
    feature_type = "both"

    folder          = create_folder()
    file_output     = f"{folder}/txt-growth-series-coefficients.txt"
    data_input      = "data.csv"
    data_output     = f"{folder}/data.pt"
    data_matched    = f"{folder}/data-matched.pt"
    file_generators = f"{folder}/txt-generators.txt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_output, alt=False)

        dataset = [(g, y, C2_clean(d)) for g, y, d in torch.load(data_output, weights_only=False)]
        torch.save(dataset, data_output)

        pairs, cache = C2_create_matched(dataset)
        torch.save(pairs, data_matched)

    # split by group order
    blocks = {}

    for pair in pairs:
        blocks.setdefault(pair[0][2].num_nodes, []).extend(pair)

    orders = sorted(blocks)

    assert len(orders) >= 5

    # results
    coefficients = {}
    results_individual = []
    results_summary = []
    results_table = []

    # experiments
    for seed in seeds:

        print(f"Seed = {seed}")

        # data : split
        shuffled = np.random.default_rng(seed).permutation(orders)

        n_test  = max(1, round(0.3 * len(orders)))
        n_valid = max(1, round(0.2 * len(orders)))

        train_set = [r for o in shuffled[n_test+n_valid:] for r in blocks[o]]

        # features
        max_d = max(C2_key(d)[2] for _, _, d in train_set)

        X_train, y_train = C2_features(train_set, max_d, enhanced=True, log_order=False)

        # model
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

        model.fit(X_train, y_train)

        # coefficients
        names = ['Order', 'Degree', 'Mean distance', 'Diameter'] + [f'p_{k}' for k in range(max_d+1)] + [f'Overflow > {max_d}']

        weights = model.named_steps['logisticregression'].coef_[0]

        for name, w in zip(names, weights):

            coefficients.setdefault(name, []).append(float(w))
            results_individual.append((seed, name, float(w)))

    # statistics
    for name, values in sorted(coefficients.items(), key=lambda x: -np.mean(np.abs(x[1]))):

        N = len(values)
        mean_signed = np.mean(values)
        mean_absolute = np.mean(np.abs(values))
        std = np.std(values, ddof=1) if N > 1 else float("nan")

        results_summary.append((name, N, mean_signed, mean_absolute, std))

    # selected features
    features = ['Diameter']
    features += sorted([name for name in coefficients if name.startswith('p_')], key=lambda name: -np.mean(np.abs(coefficients[name])))[:5]

    for name in features:

        values = np.array(coefficients[name])

        results_table.append((name, values.mean(), np.abs(values).mean(), values.std(ddof=1)))

    # save generating sets
    with open(file_generators, "w") as f:

        for key, value in cache.items():

            f.write(f'{key}: {None if value is None else (value[0], value[1][3])}\n')

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Growth-Series Coefficient Analysis\n")
        f.write(f"seeds        = {seeds}\n")
        f.write(f"R            = {R}\n")
        f.write(f"feature_type = {feature_type}\n")
        f.write(f"Matched      = {len(pairs)}\n")
        f.write(f"Orders       = {len(orders)}\n")
        f.write("Dataset      = Original matched dataset\n")
        f.write("Splitting    = Order-controlled\n")
        f.write("Model        = StandardScaler + LogisticRegression(max_iter=1000)\n")

        # individual coefficients
        f.write("\n\nCOEFFICIENTS (Individual seeds)\n")
        f.write(f"{'Seed':<8}, {'Feature':<22}, {'Coefficient':<14}\n")

        for seed, name, weight in results_individual:

            f.write(f"{seed:<8}, {name:<22}, {weight:<14.8f}\n")

        # summary
        f.write("\n\nSTANDARDIZED LR COEFFICIENTS (Positive = Solvable)\n")
        f.write(f"{'Feature':<22}, {'N seeds':<10}, {'Mean signed':<14}, {'Mean absolute':<14}, {'STD':<10}\n")

        for name, N, mean_signed, mean_absolute, std in results_summary:

            f.write(f"{name:<22}, {N:<10}, {mean_signed:<14.4f}, {mean_absolute:<14.4f}, {std:<10.4f}\n")

        # selected features
        f.write("\n\nSELECTED FEATURES\n")
        f.write(f"{'Feature':<12}, {'Mean signed':<12}, {'Mean absolute':<14}, {'STD':<10}\n")

        for name, mean_signed, mean_absolute, std in results_table:

            f.write(f"{name:<12}, {mean_signed:<12.4f}, {mean_absolute:<14.4f}, {std:<10.4f}\n")

if (0): # C1 : Enhanced Baselines : Statistical Significance

    # para
    configs      = ['S'] # ['S', 'A', 'SL2', 'PSL2']
    # seeds        = list(range(40))
    seeds        = list(range(2))
    model_type   = GroupGCN
    # experiments  = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    experiments  = [((2, 32, 32), 5, 0.005)]
    models       = ['GNN', 'LR_ext', 'RF_ext', 'GB_ext']
    alpha        = 0.05
    R            = 2000
    feature_type = "both"

    folder      = create_folder()
    file_output = f"{folder}/txt-enhanced-baselines-statistical-significance.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_output, alt=False)

    # results
    results_individual = []
    results_summary = []
    results_statistics = []

    # experiments
    for family in configs:

        results = []
        ratios = []

        for seed in seeds:

            print(f"Family = {family}, Seed = {seed}")

            # data : split
            para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}

            train_set, valid_set, test_set = data_split_iso_groups(para_split, data_output)

            for dataset in [train_set, valid_set, test_set]:
                assert len(set(row[1] for row in dataset)) == 2

            ratios.append(len(test_set) / (len(train_set) + len(valid_set)))

            # models (erase)
            erase_models()

            # GNN
            train_models(experiments, train_set, seed=seed, model_type=model_type)
            gnn_model, results_valid = valid(valid_set)

            # scores : GNN
            auc_gnn, cm = scores_gnn(gnn_model, test_set)

            tn, fp, fn, tp = cm.ravel()

            ba_gnn = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

            results_test = [("GNN", tp, fn, tn, fp, ba_gnn, auc_gnn)]

            # enhanced features
            max_diameter = GroupFeatures.max_diameter([train_set, valid_set, test_set])

            X_train, y_train = GroupFeatures.extract_dataset(train_set, max_diameter)
            X_test, y_test   = GroupFeatures.extract_dataset(test_set, max_diameter)

            # LR_ext
            model_LR = make_pipeline(StandardScaler(), LogisticRegression(max_iter=100, random_state=seed))

            model_LR.fit(X_train, y_train)

            pred_lr = model_LR.predict(X_test)
            prob_lr = model_LR.predict_proba(X_test)[:, 1]

            ba_lr  = balanced_accuracy_score(y_test, pred_lr)
            auc_lr = roc_auc_score(y_test, prob_lr)

            tn, fp, fn, tp = confusion_matrix(y_test, pred_lr, labels=[0, 1]).ravel()

            results_test.append(("LR_ext", tp, fn, tn, fp, ba_lr, auc_lr))

            # RF_ext
            model_RF = RandomForestClassifier(n_estimators=100, random_state=seed)

            model_RF.fit(X_train, y_train)

            pred_rf = model_RF.predict(X_test)
            prob_rf = model_RF.predict_proba(X_test)[:, 1]

            ba_rf  = balanced_accuracy_score(y_test, pred_rf)
            auc_rf = roc_auc_score(y_test, prob_rf)

            tn, fp, fn, tp = confusion_matrix(y_test, pred_rf, labels=[0, 1]).ravel()

            results_test.append(("RF_ext", tp, fn, tn, fp, ba_rf, auc_rf))

            # GB_ext
            model_GB = GradientBoostingClassifier(n_estimators=100, random_state=seed)

            model_GB.fit(X_train, y_train)

            pred_gb = model_GB.predict(X_test)
            prob_gb = model_GB.predict_proba(X_test)[:, 1]

            ba_gb  = balanced_accuracy_score(y_test, pred_gb)
            auc_gb = roc_auc_score(y_test, prob_gb)

            tn, fp, fn, tp = confusion_matrix(y_test, pred_gb, labels=[0, 1]).ravel()

            results_test.append(("GB_ext", tp, fn, tn, fp, ba_gb, auc_gb))

            # scores
            row = (ba_gnn, ba_lr, ba_rf, ba_gb)

            results.append(row)
            results_individual.append({"Family": family, "Seed": seed, "Train": len(train_set), "Valid size": len(valid_set), "Test size": len(test_set), "Max diameter": max_diameter, "Valid": results_valid, "Test": results_test, "BA": row})

            line = f'{seed:<8}, ' + ', '.join(f'{x:<12.4f}' for x in row)

            print(f'{family:6}, {line}')

        # summary
        scores = np.array(results)

        assert len(scores) == len(seeds)
        assert np.all(np.isfinite(scores))

        mean = scores.mean(axis=0)
        std  = scores.std(axis=0, ddof=1)

        results_summary.append((family, mean, std))

        # corrected resampled paired t-tests
        n          = len(scores)
        df         = n - 1
        ratio      = np.mean(ratios)
        correction = np.sqrt(1 / n + ratio)
        critical   = t.ppf(1 - alpha / 2, df)

        stats = []
        p_values = []

        for i, model in enumerate(models[1:], start=1):

            diff = scores[:, 0] - scores[:, i]

            mean = np.mean(diff)
            std  = np.std(diff, ddof=1)
            se   = std * correction

            if se > 0:

                t_stat = mean / se
                p      = 2 * t.sf(abs(t_stat), df)
                low    = mean - critical * se
                high   = mean + critical * se

            else:

                t_stat = np.nan
                p      = 1.0
                low    = np.nan
                high   = np.nan

            stats.append((model, mean, low, high, t_stat, p))
            p_values.append(p)

        # Holm adjustment
        adjusted = multipletests(p_values, method='holm')[1]

        for row, p_adj in zip(stats, adjusted):

            model, mean, low, high, t_stat, p = row

            comparison  = 'GNN vs ' + model
            significant = 'Yes' if p_adj < alpha else 'No'

            results_statistics.append((family, ratio, comparison, mean, low, high, t_stat, p, p_adj, significant))

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Enhanced Baselines : Statistical Significance\n")
        f.write(f"configs      = {configs}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write(f"models       = {models}\n")
        f.write(f"alpha        = {alpha}\n")
        f.write(f"R            = {R}\n")
        f.write(f"feature_type = {feature_type}\n")
        f.write("Metric       = BA\n")
        f.write("Splitting    = Isomorphism-controlled\n")
        f.write("Test         = Two-sided corrected resampled paired t-test\n")
        f.write("Holm         = Within each family (3 comparisons)\n")

        # validation
        f.write("\n\nVALID (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:

            for name, arch, epochs, rate, ba, auc in r["Valid"]:

                f.write(f"{r['Family']:<8}, {r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test
        f.write("\n\nTEST (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Seed':<6}, {'Train':<8}, {'Valid':<8}, {'Test':<8}, {'Max diameter':<14}, {'Model':<10}, {'TP':<6}, {'FN':<6}, {'TN':<6}, {'FP':<6}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:

            for name, tp, fn, tn, fp, ba, auc in r["Test"]:

                f.write(f"{r['Family']:<8}, {r['Seed']:<6}, {r['Train']:<8}, {r['Valid size']:<8}, {r['Test size']:<8}, {r['Max diameter']:<14}, {name:<10}, {tp:<6}, {fn:<6}, {tn:<6}, {fp:<6}, {ba:<10.4f}, {auc:<10.4f}\n")

        # BA comparison
        f.write("\n\nBA COMPARISON (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Seed':<8}, " + ', '.join(f'{m:<12}' for m in models) + '\n')

        for r in results_individual:

            f.write(f"{r['Family']:<8}, {r['Seed']:<8}, " + ', '.join(f'{x:<12.4f}' for x in r["BA"]) + '\n')

        # summary
        f.write("\n\nSUMMARY : BA\n")
        f.write(f"{'Family':<8}, {'Statistic':<10}, " + ', '.join(f'{m:<12}' for m in models) + '\n')

        for family, mean, std in results_summary:

            f.write(f"{family:<8}, {'AVG':<10}, " + ', '.join(f'{x:<12.4f}' for x in mean) + '\n')
            f.write(f"{family:<8}, {'STD':<10}, " + ', '.join(f'{x:<12.4f}' for x in std) + '\n')

        # statistical significance
        f.write("\n\nSTATISTICAL SIGNIFICANCE\n")
        f.write(f"{'Family':<8}, {'Ratio':<10}, {'Comparison':<18}, {'Mean_diff':<10}, {'95% CI':<22}, {'t':<10}, {'p':<14}, {'p_Holm':<14}, {'Significant':<12}\n")

        for family, ratio, comparison, mean, low, high, t_stat, p, p_adj, significant in results_statistics:

            ci = f'[{low:.4f}, {high:.4f}]'

            line = f'{family:<8}, {ratio:<10.4f}, {comparison:<18}, {mean:<10.4f}, {ci:<22}, {t_stat:<10.4f}, {p:<14.6e}, {p_adj:<14.6e}, {significant:<12}'

            print(line)
            f.write(line + '\n')

if (0): # R1-m4 : LR-enh Evaluation without Diameter

    from itertools import permutations
    from collections import deque

    # para
    #seeds         = list(range(40))
    seeds         = list(range(2))
    seed_sampling = 17
    trials        = 2000
    R             = 2000
    feature_type  = "both"

    # files
    folder             = create_folder()
    file_output        = f"{folder}/txt-lr-enh-without-diameter.txt"
    data_input         = "data.csv"
    data_output        = f"{folder}/data.pt"
    data_matched       = f"{folder}/data-matched.pt"
    data_matched_v2    = f"{folder}/data-matched-v2.pt"
    file_generators    = f"{folder}/txt-generators.txt"
    file_generators_v2 = f"{folder}/txt-generators-v2.txt"
    file_construction  = f"{folder}/txt-construction-v2.txt"

    # data : create
    if True:

        print("data (create)")

        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_output, alt=False)

        dataset = [(g,y,C2_clean(d)) for g,y,d in torch.load(data_output, weights_only=False)]
        torch.save(dataset, data_output)

        # Original matched dataset construction
        pairs = []
        cache = {}
        targets = [r for r in dataset if r[1]==0 and re.fullmatch(r'C\d+x(?:A5|A6|S5)',r[0])]

        for name,label,data in targets:

            n = int(name.split('x')[0][1:])
            order,degree,diameter = C2_key(data)
            h = order//n

            assert order == n*{'A5':60,'A6':360,'S5':120}[name.split('x')[1]]

            k = degree - len({1%n,(-1)%n}-{0})
            d = diameter - n//2
            key = (h,k,d)

            if key not in cache:
                cache[key] = None
                for kind in ['C','D']:
                    base = C2_base(h,kind,k,d)
                    if base is not None:
                        cache[key] = (kind,base)
                        break

            if cache[key] is None:
                continue

            kind,base = cache[key]
            control = C2_product(n,base)

            assert C2_key(control)==C2_key(data)

            control_name = f'C{n}x{kind}{h if kind=="C" else h//2}'
            pairs.append(((name,0,data),(control_name,1,control)))

        torch.save(pairs,data_matched)

        with open(file_generators,'w') as f:
            for key,value in cache.items():
                f.write(f'{key}: {None if value is None else (value[0],value[1][3])}\n')

        # Common-sampling matched dataset construction
        rng = random.Random(seed_sampling)

        dataset = torch.load(data_output, weights_only=False)

        targets = [r for r in dataset if r[1] == 0 and re.fullmatch(r'C\d+x(?:A5|A6|S5)', r[0])]
        controls = {'A5': 'C60', 'A6': 'D180', 'S5': 'D60'}
        orders_H = {'A5': 60, 'A6': 360, 'S5': 120}

        def group_spec(name):

            kind, m = name[0], int(name[1:])

            if kind in ('A', 'S'):

                elements = [p for p in permutations(range(m))
                            if kind == 'S' or sum(p[i] > p[j] for i in range(m) for j in range(i+1,m)) % 2 == 0]

                identity = tuple(range(m))

                def mul(u,v): return tuple(u[v[i]] for i in range(m))
                def inv(u): return tuple(u.index(i) for i in range(m))

            else:

                elements = [(a,b) for a in range(m) for b in range(1 if kind == 'C' else 2)]
                identity = (0,0)

                def mul(u,v): return ((u[0]+(-1)**u[1]*v[0])%m,(u[1]+v[1])%2)
                def inv(u): return ((-(-1)**u[1]*u[0])%m,u[1])

            singles = [u for u in elements if u != identity and inv(u) == u]
            doubles = [u for u in elements if u != identity and u < inv(u)]

            return elements, identity, mul, inv, singles, doubles

        def feasible(spec,k):

            return {j for j in range(k+1) if j <= len(spec[4]) and (k-j)%2 == 0 and (k-j)//2 <= len(spec[5])}

        def sample_pool(spec,k,choices):

            elements, identity, mul, inv, singles, doubles = spec
            pool, seen = {}, set()

            for _ in range(trials):

                j = rng.choice(choices)
                gens = rng.sample(singles,j)

                for u in rng.sample(doubles,(k-j)//2):
                    gens.extend([u,inv(u)])

                key = tuple(sorted(gens))

                if key in seen:
                    continue

                seen.add(key)

                distances = {identity:0}
                queue = deque([identity])

                while queue:

                    u = queue.popleft()

                    for g in key:

                        v = mul(u,g)

                        if v not in distances:
                            distances[v] = distances[u]+1
                            queue.append(v)

                if len(distances) != len(elements):
                    continue

                pool.setdefault((j,max(distances.values())),[]).append((key,distances))

            return pool, len(seen)

        def make_base(spec, sample):

            gens, distances = sample
            mul = spec[2]
            nodes = sorted(distances)
            index = {u:i for i,u in enumerate(nodes)}
            edges = [(index[u],index[mul(u,g)]) for u in nodes for g in gens]

            return nodes, edges, distances, gens

        pairs, cache = [], {}

        with open(file_construction,'w') as f, open(file_generators_v2,'w') as log:

            f.write(f'Seed={seed_sampling}, Attempts per side={trials}\n')

            for name,label,data in targets:

                n = int(name.split('x')[0][1:])
                family = name.split('x')[1]
                control = controls[family]
                order,degree,_ = C2_key(data)

                assert order == n*orders_H[family]

                k = degree-len({1%n,(-1)%n}-{0})
                key = (family,k)

                if key not in cache:

                    left,right = group_spec(family),group_spec(control)

                    assert len(left[0]) == len(right[0]) == orders_H[family]

                    choices = sorted(feasible(left,k) & feasible(right,k))

                    if not choices:

                        cache[key] = None

                    else:

                        P,seen_P = sample_pool(left,k,choices)
                        Q,seen_Q = sample_pool(right,k,choices)

                        common = sorted(P.keys() & Q.keys())
                        cache[key] = (left,right,P,Q,common)

                        f.write(f'{key}: involution counts={choices}, unique proposals={seen_P}/{seen_Q}, connected={sum(map(len,P.values()))}/{sum(map(len,Q.values()))}, common strata={common}\n')

                entry = cache[key]

                if entry is None or not entry[4]:

                    f.write(f'{name}, Unmatched\n')
                    continue

                left,right,P,Q,common = entry

                stratum = rng.choice(common)

                base0 = make_base(left,rng.choice(P[stratum]))
                base1 = make_base(right,rng.choice(Q[stratum]))

                d0,d1 = C2_product(n,base0),C2_product(n,base1)

                assert C2_key(d0) == C2_key(d1) == (order,degree,n//2+stratum[1])

                control_name = f'C{n}x{control}'

                pairs.append(((name,0,d0),(control_name,1,d1)))

                line = f'{name}, {control_name}, {order}, {degree}, {C2_key(d0)[2]}, Matched'

                print(line)
                f.write(line+'\n')
                f.flush()

                log.write(f'{name}: {base0[3]}\n{control_name}: {base1[3]}\n')

            f.write(f'Matched = {len(pairs)} / {len(targets)}\n')

            for label in [0,1]:

                diam = np.array([C2_key(pair[label][2])[2] for pair in pairs])

                if len(diam)>1:
                    f.write(f'Class {label}, N={len(diam)}, Mean={diam.mean():.4f}, STD={diam.std(ddof=1):.4f}, Median={np.median(diam):.4f}, Min={diam.min()}, Max={diam.max()}\n')

        assert len({pair[0][2].num_nodes for pair in pairs}) >= 5, 'Too few matched orders'

        torch.save(pairs,data_matched_v2)

        print(f'Matched = {len(pairs)} / {len(targets)}')

    # configs
    configs = [("Original", data_matched), ("Common", data_matched_v2)]

    # results
    results_individual = []
    results_summary = []
    results_datasets = []

    # experiments
    for config, filename in configs:

        pairs = torch.load(filename, weights_only=False)

        # Split by group order
        blocks = {}

        for pair in pairs:
            blocks.setdefault(pair[0][2].num_nodes, []).extend(pair)

        orders = sorted(blocks)

        assert len(orders) >= 5

        results_datasets.append((config, len(pairs), len(orders)))

        results = []

        for seed in seeds:

            print(f"Dataset = {config}, Seed = {seed}")

            # data : split
            shuffled = np.random.default_rng(seed).permutation(orders)

            n_test  = max(1, round(0.3 * len(orders)))
            n_valid = max(1, round(0.2 * len(orders)))

            test_set  = [r for o in shuffled[:n_test] for r in blocks[o]]
            train_set = [r for o in shuffled[n_test+n_valid:] for r in blocks[o]]

            max_d = max(C2_key(d)[2] for _, _, d in train_set)

            # features
            def features(rows):

                X, y = [], []

                for _, label, data in rows:

                    order, degree, diam = C2_key(data)

                    p = np.bincount(data.x[:, 1].long().cpu().numpy(), minlength=max_d+1) / order

                    # Diameter excluded
                    row = [order, degree, float(data.x[:, 1].mean())]

                    row += p[:max_d+1].tolist()
                    row += [p[max_d+1:].sum()]

                    X.append(row)
                    y.append(label)

                return np.array(X), np.array(y)

            X_train, y_train = features(train_set)
            X_test, y_test   = features(test_set)

            # model
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

            model.fit(X_train, y_train)

            # scores
            pred = model.predict(X_test)
            prob = model.predict_proba(X_test)[:, 1]

            ba = balanced_accuracy_score(y_test, pred)
            auc = roc_auc_score(y_test, prob)

            tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0,1]).ravel()

            results.append((ba, auc))
            results_individual.append((config, seed, len(train_set), len(test_set), max_d, tp, fn, tn, fp, ba, auc))

            print(f'{config:<10}, {seed:<8}, {ba:<10.4f}, {auc:<10.4f}')

        # summary
        values = np.array(results)

        mean = values.mean(axis=0)
        std  = values.std(axis=0, ddof=1)

        low, high = confidence_interval(mean, std, len(values))

        results_summary.append((config, mean, std, low, high))

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ           = LR-enh Evaluation without Diameter\n")
        f.write(f"seeds         = {seeds}\n")
        f.write(f"seed_sampling = {seed_sampling}\n")
        f.write(f"trials        = {trials}\n")
        f.write(f"R             = {R}\n")
        f.write(f"feature_type  = {feature_type}\n")
        f.write("Splitting     = Order-controlled\n")
        f.write("Model         = StandardScaler + LogisticRegression(max_iter=1000)\n")
        f.write("Diameter      = Explicit feature excluded\n")

        # datasets
        f.write("\n\nDATASETS\n")
        f.write(f"{'Dataset':<12}, {'Matched pairs':<16}, {'Distinct orders':<16}\n")

        for config, N, n_orders in results_datasets:
            f.write(f"{config:<12}, {N:<16}, {n_orders:<16}\n")

        # test
        f.write("\n\nTEST (Individual seeds)\n")
        f.write(f"{'Dataset':<12}, {'Seed':<8}, {'Train':<8}, {'Test':<8}, {'Max diameter':<14}, {'TP':<6}, {'FN':<6}, {'TN':<6}, {'FP':<6}, {'BA':<10}, {'AUC':<10}\n")

        for config, seed, n_train, n_test, max_d, tp, fn, tn, fp, ba, auc in results_individual:
            f.write(f"{config:<12}, {seed:<8}, {n_train:<8}, {n_test:<8}, {max_d:<14}, {tp:<6}, {fn:<6}, {tn:<6}, {fp:<6}, {ba:<10.4f}, {auc:<10.4f}\n")

        # summary
        f.write("\n\nSUMMARY\n")
        f.write(f"{'Dataset':<12}, {'BA Mean':<10}, {'BA STD':<10}, {'BA CI Low':<10}, {'BA CI High':<11}, {'AUC Mean':<10}, {'AUC STD':<10}, {'AUC CI Low':<10}, {'AUC CI High':<11}\n")

        for config, mean, std, low, high in results_summary:
            f.write(f"{config:<12}, {mean[0]:<10.4f}, {std[0]:<10.4f}, {low[0]:<10.4f}, {high[0]:<11.4f}, {mean[1]:<10.4f}, {std[1]:<10.4f}, {low[1]:<10.4f}, {high[1]:<11.4f}\n")

if (0): # R1-M1-ver1 : Common-Sampling : Validation-Based Model Selection

   
    # para
    #seeds         = list(range(40))
    seeds         = list(range(2))
    seed_sampling = 17
    trials        = 2000
    R             = 2000
    feature_type  = "both"

    experiments = [
        ((2, 32, 32), 10, 0.005),
        # ((2, 32, 32), 5, 0.005),
        # ((2, 64, 64), 100, 0.002),
        # ((2, 64, 64), 200, 0.001)
    ]

    # files
    folder            = create_folder()
    file_output       = f"{folder}/txt-results-M1.txt"
    data_input        = "data.csv"
    data_output       = f"{folder}/data.pt"
    data_matched      = f"{folder}/data-matched-v2.pt"
    file_generators   = f"{folder}/txt-generators-v2.txt"
    file_construction = f"{folder}/txt-construction-v2.txt"

    # data : create
    if True:

        print("data (create)")

        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_output, alt=False)

        dataset = [(g,y,C2_clean(d)) for g,y,d in torch.load(data_output, weights_only=False)]
        torch.save(dataset, data_output)

        # Common generating-set sampling
        rng = random.Random(seed_sampling)

        dataset = torch.load(data_output, weights_only=False)

        targets = [r for r in dataset if r[1] == 0 and re.fullmatch(r'C\d+x(?:A5|A6|S5)', r[0])]
        controls = {'A5': 'C60', 'A6': 'D180', 'S5': 'D60'}
        orders_H = {'A5': 60, 'A6': 360, 'S5': 120}

        def group_spec(name):

            kind, m = name[0], int(name[1:])

            if kind in ('A', 'S'):

                elements = [p for p in permutations(range(m))
                            if kind == 'S' or sum(p[i] > p[j] for i in range(m) for j in range(i+1,m)) % 2 == 0]

                identity = tuple(range(m))

                def mul(u,v): return tuple(u[v[i]] for i in range(m))
                def inv(u): return tuple(u.index(i) for i in range(m))

            else:

                elements = [(a,b) for a in range(m) for b in range(1 if kind == 'C' else 2)]
                identity = (0,0)

                def mul(u,v): return ((u[0]+(-1)**u[1]*v[0])%m,(u[1]+v[1])%2)
                def inv(u): return ((-(-1)**u[1]*u[0])%m,u[1])

            singles = [u for u in elements if u != identity and inv(u) == u]
            doubles = [u for u in elements if u != identity and u < inv(u)]

            return elements, identity, mul, inv, singles, doubles

        def feasible(spec,k):

            return {j for j in range(k+1) if j <= len(spec[4]) and (k-j)%2 == 0 and (k-j)//2 <= len(spec[5])}

        def sample_pool(spec,k,choices):

            elements, identity, mul, inv, singles, doubles = spec
            pool, seen = {}, set()

            for _ in range(trials):

                j = rng.choice(choices)
                gens = rng.sample(singles,j)

                for u in rng.sample(doubles,(k-j)//2):
                    gens.extend([u,inv(u)])

                key = tuple(sorted(gens))

                if key in seen:
                    continue

                seen.add(key)

                distances = {identity:0}
                queue = deque([identity])

                while queue:

                    u = queue.popleft()

                    for g in key:

                        v = mul(u,g)

                        if v not in distances:
                            distances[v] = distances[u]+1
                            queue.append(v)

                if len(distances) != len(elements):
                    continue

                # Store only generators and distances; build edges after matching.
                pool.setdefault((j,max(distances.values())),[]).append((key,distances))

            return pool, len(seen)

        def make_base(spec, sample):

            gens, distances = sample
            mul = spec[2]
            nodes = sorted(distances)
            index = {u:i for i,u in enumerate(nodes)}
            edges = [(index[u],index[mul(u,g)]) for u in nodes for g in gens]

            return nodes, edges, distances, gens

        pairs, cache = [], {}

        with open(file_construction,'w') as f, open(file_generators,'w') as log:

            f.write(f'Seed={seed_sampling}, Attempts per side={trials}\n')

            for name,label,data in targets:

                n = int(name.split('x')[0][1:])
                family = name.split('x')[1]
                control = controls[family]
                order,degree,_ = C2_key(data)

                assert order == n*orders_H[family]

                k = degree-len({1%n,(-1)%n}-{0})
                key = (family,k)

                if key not in cache:

                    left,right = group_spec(family),group_spec(control)

                    assert len(left[0]) == len(right[0]) == orders_H[family]

                    choices = sorted(feasible(left,k) & feasible(right,k))

                    if not choices:

                        cache[key] = None

                    else:

                        P,seen_P = sample_pool(left,k,choices)
                        Q,seen_Q = sample_pool(right,k,choices)

                        common = sorted(P.keys() & Q.keys())
                        cache[key] = (left,right,P,Q,common)

                        f.write(f'{key}: involution counts={choices}, unique proposals={seen_P}/{seen_Q}, connected={sum(map(len,P.values()))}/{sum(map(len,Q.values()))}, common strata={common}\n')

                entry = cache[key]

                if entry is None or not entry[4]:

                    f.write(f'{name}, Unmatched\n')
                    continue

                left,right,P,Q,common = entry

                stratum = rng.choice(common)

                base0 = make_base(left,rng.choice(P[stratum]))
                base1 = make_base(right,rng.choice(Q[stratum]))

                d0,d1 = C2_product(n,base0),C2_product(n,base1)

                assert C2_key(d0) == C2_key(d1) == (order,degree,n//2+stratum[1])

                control_name = f'C{n}x{control}'

                pairs.append(((name,0,d0),(control_name,1,d1)))

                line = f'{name}, {control_name}, {order}, {degree}, {C2_key(d0)[2]}, Matched'

                print(line)
                f.write(line+'\n')
                f.flush()

                log.write(f'{name}: {base0[3]}\n{control_name}: {base1[3]}\n')

            f.write(f'Matched = {len(pairs)} / {len(targets)}\n')

            for label in [0,1]:

                diam = np.array([C2_key(pair[label][2])[2] for pair in pairs])

                if len(diam)>1:
                    f.write(f'Class {label}, N={len(diam)}, Mean={diam.mean():.4f}, STD={diam.std(ddof=1):.4f}, Median={np.median(diam):.4f}, Min={diam.min()}, Max={diam.max()}\n')

        assert len({pair[0][2].num_nodes for pair in pairs}) >= 5, 'Too few matched orders'

        torch.save(pairs,data_matched)

        print(f'Matched = {len(pairs)} / {len(targets)}')

    # data : load
    pairs = torch.load(data_matched, weights_only=False)

    # Split by group order
    blocks = {}

    for pair in pairs:
        blocks.setdefault(pair[0][2].num_nodes, []).extend(pair)

    orders = sorted(blocks)

    assert len(orders) >= 5, 'Too few distinct matched orders for evaluation'

    # models
    models = ['GNN', 'LR', 'DT', 'RF', 'LR-enh', 'RF-enh', 'GB-enh']
    results = {model: [] for model in models}
    selected = []

    results_valid = []
    results_test = []
    results_raw = []

    # experiments
    for seed in seeds:

        print(f'R1-M1 : seed = {seed}')

        # data : split
        shuffled = np.random.default_rng(seed).permutation(orders)

        n_test  = max(1, round(0.3 * len(orders)))
        n_valid = max(1, round(0.2 * len(orders)))

        test_set  = [r for o in shuffled[:n_test] for r in blocks[o]]
        valid_set = [r for o in shuffled[n_test:n_test+n_valid] for r in blocks[o]]
        train_set = [r for o in shuffled[n_test+n_valid:] for r in blocks[o]]

        for rows in [train_set, valid_set, test_set]:
            assert {r[1] for r in rows} == {0, 1}

        # GNN : train
        shutil.rmtree("folder/models",ignore_errors=True)
        train_models(experiments, train_set, seed=seed, model_type=GroupGCN)

        # GNN : validation-based model selection
        model, valid_rows = valid(valid_set)

        for row in valid_rows:
            results_valid.append((seed,*row))

        arch   = (model.input_dim, model.hidden_dim, model.gnn_output_dim)
        epochs = model.epochs
        rate   = model.rate

        selected.append((arch, epochs, rate))

        # GNN : test
        auc, cm = scores_gnn(model, test_set)
        tn, fp, fn, tp = cm.ravel()
        ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

        results['GNN'].append((ba, auc))
        results_test.append((seed,'GNN',tp,fn,tn,fp,ba,auc))

        # Basic and enhanced structural features
        max_d = max(C2_key(d)[2] for _, _, d in train_set)

        def features(rows, enhanced, log_order=False):

            X, y = [], []

            for _, label, data in rows:

                order, degree, diam = C2_key(data)
                row = [np.log(order) if log_order else order, degree]

                if enhanced:

                    p = np.bincount(data.x[:, 1].long().cpu().numpy(), minlength=max_d+1) / order

                    row += [float(data.x[:, 1].mean()), diam] + p[:max_d+1].tolist() + [p[max_d+1:].sum()]

                X.append(row)
                y.append(label)

            return np.array(X), np.array(y)

        # baseline models
        configs = [
            ('LR', False, True, LogisticRegression(max_iter=1000)),
            ('DT', False, False, DecisionTreeClassifier(max_depth=3, random_state=seed)),
            ('RF', False, False, RandomForestClassifier(n_estimators=100, random_state=seed)),
            ('LR-enh', True, False, make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
            ('RF-enh', True, False, RandomForestClassifier(n_estimators=100, random_state=seed)),
            ('GB-enh', True, False, GradientBoostingClassifier(random_state=seed))
        ]

        for name, enhanced, log_order, model in configs:

            X_train, y_train = features(train_set, enhanced, log_order)
            X_test, y_test   = features(test_set, enhanced, log_order)

            model.fit(X_train, y_train)

            ba  = balanced_accuracy_score(y_test, model.predict(X_test))
            auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

            results[name].append((ba, auc))

            tn,fp,fn,tp = confusion_matrix(y_test,model.predict(X_test),labels=[0,1]).ravel()

            results_test.append((seed,name,tp,fn,tn,fp,ba,auc))

        # results : current seed
        values = [results[name][-1][0] for name in models]
        values += [results[name][-1][1] for name in models]

        results_raw.append((seed,values,arch,epochs,rate))

        line = f'{seed:<8}, '
        line += ', '.join(f'{v:<12.4f}' for v in values)
        line += f', {str(arch):<18}, {epochs:<8}, {rate:<8}'

        print(line)

    # save results
    with open(file_output,'w') as f:

        # para
        f.write('OBJ           = Common-Sampling : Validation-Based Model Selection\n')
        f.write(f'seeds         = {seeds}\n')
        f.write(f'seed_sampling = {seed_sampling}\n')
        f.write(f'trials        = {trials}\n')
        f.write(f'R             = {R}\n')
        f.write(f'feature_type  = {feature_type}\n')
        f.write(f'experiments   = {experiments}\n')
        f.write(f'matched pairs = {len(pairs)}\n')
        f.write(f'distinct orders = {len(orders)}\n')

        # validation results
        f.write('\nGNN Validation Results\n\n')

        f.write(f"{'Seed':6}, {'Model':15}, {'Architecture':18}, {'Epochs':8}, {'Rate':8}, {'BA':8}, {'AUC':8}\n")

        for seed,name,arch,epochs,rate,ba,auc in results_valid:

            f.write(f'{seed:<6}, {name:15}, {str(arch):18}, {epochs:<8}, {rate:<8.4f}, {ba:<8.4f}, {auc:<8.4f}\n')

        # test results
        f.write('\nTest Results\n\n')

        f.write(f"{'Seed':6}, {'Model':10}, {'TP':5}, {'FN':5}, {'TN':5}, {'FP':5}, {'BA':8}, {'AUC':8}\n")

        for seed,name,tp,fn,tn,fp,ba,auc in results_test:

            f.write(f'{seed:<6}, {name:10}, {tp:<5}, {fn:<5}, {tn:<5}, {fp:<5}, {ba:<8.4f}, {auc:<8.4f}\n')

        # results per seed
        f.write(f'\nR1-M1 : Common-Sampling ({len(seeds)} seeds)\n')
        f.write('Validation-Based Model Selection\n\n')

        headers = [f'{metric}_{name}' for metric in ['BA', 'AUC'] for name in models]

        f.write(f"{'Seed':<8}, ")
        f.write(', '.join(f'{h:<12}' for h in headers))
        f.write(f", {'Architecture':<18}, {'Epochs':<8}, {'Rate':<8}\n")

        for seed,values,arch,epochs,rate in results_raw:

            line = f'{seed:<8}, '
            line += ', '.join(f'{v:<12.4f}' for v in values)
            line += f', {str(arch):<18}, {epochs:<8}, {rate:<8}'

            f.write(line + '\n')

        # summary
        f.write('\nSummary : Mean, STD and 95% CI\n\n')

        f.write(f"{'Model':10}, {'BA Mean':10}, {'BA STD':10}, {'BA CI Low':10}, {'BA CI High':11}, {'AUC Mean':10}, {'AUC STD':10}, {'AUC CI Low':10}, {'AUC CI High':11}\n")

        for name in models:

            values = np.array(results[name])
            mean   = values.mean(axis=0)
            std    = values.std(axis=0, ddof=1)

            low, high = confidence_interval(mean, std, len(values))

            f.write(f'{name:10}, {mean[0]:<10.4f}, {std[0]:<10.4f}, {low[0]:<10.4f}, {high[0]:<11.4f}, {mean[1]:<10.4f}, {std[1]:<10.4f}, {low[1]:<10.4f}, {high[1]:<11.4f}\n')

        # GNN : selected configurations
        f.write('\nGNN : Validation-Based Configuration Selection\n\n')

        f.write(f"{'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'Count':<10}\n")

        for arch, epochs, rate in experiments:

            count = selected.count((arch, epochs, rate))

            f.write(f'{str(arch):<18}, {epochs:<10}, {rate:<10}, {count:<10}\n')

if (0): # R1-M1-ver2 : Common-Sampling : Distinct Generating Sets

    
    
    # para
    seed_sampling = 17
    trials        = 2000
    R             = 2000
    feature_type  = "both"

    # files
    folder            = create_folder()
    file_output       = f"{folder}/txt-results-M1-generators.txt"
    data_input        = "data.csv"
    data_output       = f"{folder}/data.pt"
    data_matched      = f"{folder}/data-matched-v2.pt"
    file_generators   = f"{folder}/txt-generators-v2.txt"
    file_construction = f"{folder}/txt-construction-v2.txt"

    # data : create
    if True:

        print("data (create)")

        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_output, alt=False)

        dataset = [(g,y,C2_clean(d)) for g,y,d in torch.load(data_output, weights_only=False)]
        torch.save(dataset, data_output)

        # Common generating-set sampling
        rng = random.Random(seed_sampling)

        dataset = torch.load(data_output, weights_only=False)

        targets = [r for r in dataset if r[1] == 0 and re.fullmatch(r'C\d+x(?:A5|A6|S5)', r[0])]
        controls = {'A5': 'C60', 'A6': 'D180', 'S5': 'D60'}
        orders_H = {'A5': 60, 'A6': 360, 'S5': 120}

        def group_spec(name):

            kind, m = name[0], int(name[1:])

            if kind in ('A', 'S'):

                elements = [p for p in permutations(range(m))
                            if kind == 'S' or sum(p[i] > p[j] for i in range(m) for j in range(i+1,m)) % 2 == 0]

                identity = tuple(range(m))

                def mul(u,v): return tuple(u[v[i]] for i in range(m))
                def inv(u): return tuple(u.index(i) for i in range(m))

            else:

                elements = [(a,b) for a in range(m) for b in range(1 if kind == 'C' else 2)]
                identity = (0,0)

                def mul(u,v): return ((u[0]+(-1)**u[1]*v[0])%m,(u[1]+v[1])%2)
                def inv(u): return ((-(-1)**u[1]*u[0])%m,u[1])

            singles = [u for u in elements if u != identity and inv(u) == u]
            doubles = [u for u in elements if u != identity and u < inv(u)]

            return elements, identity, mul, inv, singles, doubles

        def feasible(spec,k):

            return {j for j in range(k+1) if j <= len(spec[4]) and (k-j)%2 == 0 and (k-j)//2 <= len(spec[5])}

        def sample_pool(spec,k,choices):

            elements, identity, mul, inv, singles, doubles = spec
            pool, seen = {}, set()

            for _ in range(trials):

                j = rng.choice(choices)
                gens = rng.sample(singles,j)

                for u in rng.sample(doubles,(k-j)//2):
                    gens.extend([u,inv(u)])

                key = tuple(sorted(gens))

                if key in seen:
                    continue

                seen.add(key)

                distances = {identity:0}
                queue = deque([identity])

                while queue:

                    u = queue.popleft()

                    for g in key:

                        v = mul(u,g)

                        if v not in distances:
                            distances[v] = distances[u]+1
                            queue.append(v)

                if len(distances) != len(elements):
                    continue

                pool.setdefault((j,max(distances.values())),[]).append((key,distances))

            return pool, len(seen)

        def make_base(spec, sample):

            gens, distances = sample
            mul = spec[2]
            nodes = sorted(distances)
            index = {u:i for i,u in enumerate(nodes)}
            edges = [(index[u],index[mul(u,g)]) for u in nodes for g in gens]

            return nodes, edges, distances, gens

        pairs, cache = [], {}

        with open(file_construction,'w') as f, open(file_generators,'w') as log:

            f.write(f'Seed={seed_sampling}, Attempts per side={trials}\n')

            for name,label,data in targets:

                n = int(name.split('x')[0][1:])
                family = name.split('x')[1]
                control = controls[family]
                order,degree,_ = C2_key(data)

                assert order == n*orders_H[family]

                k = degree-len({1%n,(-1)%n}-{0})
                key = (family,k)

                if key not in cache:

                    left,right = group_spec(family),group_spec(control)

                    assert len(left[0]) == len(right[0]) == orders_H[family]

                    choices = sorted(feasible(left,k) & feasible(right,k))

                    if not choices:

                        cache[key] = None

                    else:

                        P,seen_P = sample_pool(left,k,choices)
                        Q,seen_Q = sample_pool(right,k,choices)

                        common = sorted(P.keys() & Q.keys())
                        cache[key] = (left,right,P,Q,common)

                        f.write(f'{key}: involution counts={choices}, unique proposals={seen_P}/{seen_Q}, connected={sum(map(len,P.values()))}/{sum(map(len,Q.values()))}, common strata={common}\n')

                entry = cache[key]

                if entry is None or not entry[4]:

                    f.write(f'{name}, Unmatched\n')
                    continue

                left,right,P,Q,common = entry

                stratum = rng.choice(common)

                base0 = make_base(left,rng.choice(P[stratum]))
                base1 = make_base(right,rng.choice(Q[stratum]))

                d0,d1 = C2_product(n,base0),C2_product(n,base1)

                assert C2_key(d0) == C2_key(d1) == (order,degree,n//2+stratum[1])

                control_name = f'C{n}x{control}'

                pairs.append(((name,0,d0),(control_name,1,d1)))

                line = f'{name}, {control_name}, {order}, {degree}, {C2_key(d0)[2]}, Matched'

                print(line)
                f.write(line+'\n')
                f.flush()

                log.write(f'{name}: {base0[3]}\n{control_name}: {base1[3]}\n')

            f.write(f'Matched = {len(pairs)} / {len(targets)}\n')

            for label in [0,1]:

                diam = np.array([C2_key(pair[label][2])[2] for pair in pairs])

                if len(diam)>1:
                    f.write(f'Class {label}, N={len(diam)}, Mean={diam.mean():.4f}, STD={diam.std(ddof=1):.4f}, Median={np.median(diam):.4f}, Min={diam.min()}, Max={diam.max()}\n')

        assert len({pair[0][2].num_nodes for pair in pairs}) >= 5, 'Too few matched orders'

        torch.save(pairs,data_matched)

        print(f'Matched = {len(pairs)} / {len(targets)}')

    # data : load
    pairs = torch.load(data_matched, weights_only=False)
    controls = {'A5': 'C60', 'A6': 'D180', 'S5': 'D60'}

    # read : sampled base generating sets
    generators = {}

    with open(file_generators, 'r') as f:

        for line in f:

            name, value = line.strip().split(':', 1)

            assert name not in generators

            generators[name] = tuple(sorted(ast.literal_eval(value.strip())))

    # count : distinct generating sets
    strata = {}

    for pair in pairs:

        name0, _, data0 = pair[0]
        name1, _, data1 = pair[1]

        n = int(name0.split('x')[0][1:])
        family = name0.split('x')[1]
        control = controls[family]

        assert name1 == f'C{n}x{control}'

        diam = C2_key(data0)[2] - n//2

        assert C2_key(data0) == C2_key(data1)

        g0 = generators[name0]
        g1 = generators[name1]

        # involutions : non-solvable side
        j0 = sum(
            tuple(g.index(i) for i in range(len(g))) == g
            and tuple(g) != tuple(range(len(g)))
            for g in g0
        )

        # involutions : solvable side
        m = int(control[1:])

        j1 = sum(
            (a + (-1)**b * a) % m == 0
            and (a, b) != (0, 0)
            for a, b in g1
        )

        assert j0 == j1
        assert len(g0) == len(g1)

        # stratum
        key = (family, control, len(g0), j0, diam)

        entry = strata.setdefault(key, [0, set(), set()])

        entry[0] += 1
        entry[1].add(g0)
        entry[2].add(g1)

    assert sum(v[0] for v in strata.values()) == len(pairs)

    # save results
    with open(file_output, 'w') as f:

        f.write('OBJ           = Common-Sampling : Distinct selected base generating sets\n')
        f.write(f'seed_sampling = {seed_sampling}\n')
        f.write(f'trials        = {trials}\n')
        f.write(f'R             = {R}\n')
        f.write(f'feature_type  = {feature_type}\n')
        f.write(f'matched pairs = {len(pairs)}\n')

        f.write('\nR1-M1 : Distinct selected base generating sets\n\n')

        header = 'Non-solvable, Solvable, Base degree, Involutions, Base diameter, Pairs, Distinct NS, Distinct S'

        print(header)
        f.write(header + '\n')

        for key, (count, left, right) in sorted(strata.items()):

            line = ', '.join(map(str, (*key, count, len(left), len(right))))

            print(line)
            f.write(line + '\n')

if (0): # R1-M2-ver1 : Dataset Construction

    # para
    R            = 2000
    feature_type = "both"

    folder      = create_folder()
    file_output = f"{folder}/txt-dataset-construction.txt"
    data_input  = "data.csv"
    data_P0     = f"{folder}/protocol-0.pt"
    data_P1     = f"{folder}/protocol-1.pt"

    # data : create
    if True:

        print("data (create) : Protocol 0")
        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_P0, alt=False)

        print("data (create) : Protocol 1")
        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_P1, alt=True)

    # data : load
    dataset0 = torch.load(data_P0, weights_only=False)
    dataset1 = torch.load(data_P1, weights_only=False)

    # verification
    assert [(g, y) for g, y, _ in dataset0] == [(g, y) for g, y, _ in dataset1]

    print("Protocol 0:", len(dataset0))
    print("Protocol 1:", len(dataset1))
    print("Datasets verified successfully.")

    # results
    results = []

    for protocol, dataset in [(0, dataset0), (1, dataset1)]:

        N = len(dataset)
        solvable = sum(y == 1 for _, y, _ in dataset)
        non_solvable = sum(y == 0 for _, y, _ in dataset)

        results.append((protocol, N, solvable, non_solvable))

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Dataset Construction\n")
        f.write(f"R            = {R}\n")
        f.write(f"feature_type = {feature_type}\n")
        f.write(f"data_input   = {data_input}\n")

        # results
        f.write("\n\nDATASETS\n")
        f.write(f"{'Protocol':<10}, {'Total':<10}, {'Solvable':<12}, {'Non-solvable':<14}\n")

        for protocol, N, solvable, non_solvable in results:
            f.write(f"{protocol:<10}, {N:<10}, {solvable:<12}, {non_solvable:<14}\n")

        # verification
        f.write("\n\nVERIFICATION\n")
        f.write("Identical group names = Yes\n")
        f.write("Identical labels      = Yes\n")
        f.write("Identical ordering    = Yes\n")
        f.write("Datasets verified successfully.\n")

if (0): # R1-M2-ver2 : Iso-Controlled Cross-Generating-Set Evaluation

    # para
    families     = ['S'] # ["S", "A", "SL2", "PSL2"]
    directions   = [(0, 1), (1, 0)]
    # seeds        = list(range(40))
    seeds        = list(range(2))
    model_type   = GroupGCN
    experiments  = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]
    R            = 2000
    feature_type = "both"
    resume       = False

    folder      = create_folder()
    file_output = f"{folder}/txt-results-M2.txt"
    data_input  = "data.csv"
    data_P0     = f"{folder}/protocol-0.pt"
    data_P1     = f"{folder}/protocol-1.pt"

    # data : create
    if True:

        print("data (create) : Protocol 0")
        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_P0, alt=False)

        print("data (create) : Protocol 1")
        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_P1, alt=True)

    # verify identical groups and labels
    dataset0 = torch.load(data_P0, weights_only=False)
    dataset1 = torch.load(data_P1, weights_only=False)

    assert [(g, y) for g, y, _ in dataset0] == [(g, y) for g, y, _ in dataset1]

    # results
    results_individual = []
    results_summary = []

    # experiments
    for family in families:

        for p_train, p_test in directions:

            data_train = f"{folder}/protocol-{p_train}.pt"
            data_test  = f"{folder}/protocol-{p_test}.pt"
            direction  = f"P{p_train}->P{p_test}"

            results = []

            for seed in seeds:

                # optional : original skipping conditions
                if resume:

                    if family in ["S", "A"]:
                        continue

                    if family == "SL2":

                        if direction == "P0->P1":
                            continue

                        if direction == "P1->P0" and seed < 29:
                            continue

                print(f"\n{family}, {direction}, Seed: {seed}")

                # data : split
                para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}

                train_set, valid_set, test_input = data_split_iso_groups(para_split, data_train)
                train_other, valid_other, test_set = data_split_iso_groups(para_split, data_test)

                # verify identical partitions across protocols
                for a, b in [(train_set, train_other), (valid_set, valid_other), (test_input, test_set)]:

                    assert [(g, y) for g, y, _ in a] == [(g, y) for g, y, _ in b]

                    assert {row[1] for row in a} == {0, 1}

                # models (erase)
                erase_models()

                # GNN
                train_models(experiments, train_set, seed=seed, model_type=model_type)
                gnn_model, results_valid = valid(valid_set)

                # test under alternative protocol
                auc, cm = scores_gnn(gnn_model, test_set)

                tn, fp, fn, tp = cm.ravel()

                ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

                results_test = {"TP": int(tp), "FN": int(fn), "TN": int(tn), "FP": int(fp), "BA": float(ba), "AUC": float(auc)}

                results.append((ba, auc))
                results_individual.append({"Family": family, "Direction": direction, "Seed": seed, "Train": len(train_set), "Valid size": len(valid_set), "Test size": len(test_set), "Valid": results_valid, "Test": results_test})

                print(f"{family:<8}, {direction:<10}, {seed:<6}, {ba:<10.4f}, {auc:<10.4f}")

            if not results:
                continue

            # statistics
            values = np.array(results)

            mean = np.mean(values, axis=0)
            std  = np.std(values, axis=0, ddof=1)

            low, high = confidence_interval(mean, std, len(values))

            results_summary.append((family, direction, len(values), mean, std, low, high))

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ          = Iso-Controlled Cross-Generating-Set Evaluation\n")
        f.write(f"families     = {families}\n")
        f.write(f"directions   = {directions}\n")
        f.write(f"seeds        = {seeds}\n")
        f.write(f"experiments  = {experiments}\n")
        f.write(f"R            = {R}\n")
        f.write(f"feature_type = {feature_type}\n")
        f.write(f"resume       = {resume}\n")
        f.write(f"Protocol 0   = {len(dataset0)}\n")
        f.write(f"Protocol 1   = {len(dataset1)}\n")
        f.write(f"Total runs   = {len(results_individual)}\n")
        f.write("Splitting    = Isomorphism-controlled\n")

        # validation
        f.write("\n\nVALID (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Direction':<10}, {'Seed':<6}, {'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:

            for name, arch, epochs, rate, ba, auc in r["Valid"]:
                f.write(f"{r['Family']:<8}, {r['Direction']:<10}, {r['Seed']:<6}, {name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

        # test
        f.write("\n\nTEST (Individual seeds)\n")
        f.write(f"{'Family':<8}, {'Direction':<10}, {'Seed':<6}, {'Train':<8}, {'Valid':<8}, {'Test':<8}, {'TP':<6}, {'FN':<6}, {'TN':<6}, {'FP':<6}, {'BA':<10}, {'AUC':<10}\n")

        for r in results_individual:

            s = r["Test"]

            f.write(f"{r['Family']:<8}, {r['Direction']:<10}, {r['Seed']:<6}, {r['Train']:<8}, {r['Valid size']:<8}, {r['Test size']:<8}, {s['TP']:<6}, {s['FN']:<6}, {s['TN']:<6}, {s['FP']:<6}, {s['BA']:<10.4f}, {s['AUC']:<10.4f}\n")

        # summary
        f.write("\n\nSUMMARY\n")
        f.write(f"{'Family':<8}, {'Direction':<10}, {'N':<6}, {'BA Mean':<10}, {'BA STD':<10}, {'BA CI Low':<10}, {'BA CI High':<11}, {'AUC Mean':<10}, {'AUC STD':<10}, {'AUC CI Low':<10}, {'AUC CI High':<11}\n")

        for family, direction, N, mean, std, low, high in results_summary:

            f.write(f"{family:<8}, {direction:<10}, {N:<6}, {mean[0]:<10.4f}, {std[0]:<10.4f}, {low[0]:<10.4f}, {high[0]:<11.4f}, {mean[1]:<10.4f}, {std[1]:<10.4f}, {low[1]:<10.4f}, {high[1]:<11.4f}\n")

# --------------------------------------------------------- 
if (0): # R3 C1 : LR Performance Analysis

    # para
    # seeds           = list(range(40))
    seeds           = list(range(2))
    reserved_family = "S"
    ratios          = (0.5, 0.2, 0.3)
    R               = 2000
    feature_type    = "both"

    # files
    folder      = create_folder()
    file_output = f"{folder}/txt-lr-performance.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:

        print("data (create)")

        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_output, alt=False)

    # results
    results = []

    # experiments
    for seed in seeds:

        # data : split
        para_split = {
            "ratios": ratios,
            "seed": seed,
            "reserved_family": reserved_family
        }

        train_set, valid_set, test_set = data_split(para_split, data_output)

        # LR : features
        X_train, y_train = lr_features(train_set)
        X_test, y_test   = lr_features(test_set)

        # LR : train
        lr_model = LogisticRegression(max_iter=1000)
        lr_model.fit(X_train, y_train)

        # LR : test
        pred = lr_model.predict(X_test)
        prob = lr_model.predict_proba(X_test)[:, 1]

        # metrics
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()

        recall_s  = tp / (tp + fn)
        recall_ns = tn / (tn + fp)

        ba  = 0.5 * (recall_s + recall_ns)
        auc = roc_auc_score(y_test, prob)

        results.append((tp, fn, tn, fp, ba, auc, recall_s, recall_ns))

        print(f"Seed: {seed}, BA: {ba:.4f}, AUC: {auc:.4f}")

    results = np.array(results)

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ             = LR Performance Analysis\n")
        f.write(f"seeds           = {seeds}\n")
        f.write(f"reserved_family = {reserved_family}\n")
        f.write(f"ratios          = {ratios}\n")
        f.write(f"R               = {R}\n")
        f.write(f"feature_type    = {feature_type}\n")

        # test
        f.write("\n\nTEST (Individual seeds)\n")

        f.write(f"{'Seed':<8}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<10}, {'AUC':<10}, {'Recall_S':<12}, {'Recall_NS':<12}\n")

        for seed, row in zip(seeds, results):

            tp, fn, tn, fp, ba, auc, recall_s, recall_ns = row

            f.write(f"{seed:<8}, {int(tp):<8}, {int(fn):<8}, {int(tn):<8}, {int(fp):<8}, {ba:<10.4f}, {auc:<10.4f}, {recall_s:<12.4f}, {recall_ns:<12.4f}\n")

        # summary
        f.write("\n\nSUMMARY\n")

        columns = ["Statistic", "TP", "FN", "TN", "FP", "BA", "AUC", "Recall_S", "Recall_NS"]

        f.write(", ".join(f"{c:<12}" for c in columns) + "\n")

        for name, row in [("Mean", results.mean(axis=0)), ("Std", results.std(axis=0))]:

            f.write(f"{name:<12}, " + ", ".join(f"{x:<12.4f}" for x in row) + "\n")



# technical 
# --------------------------------------------------------- 
if (0): # data (statistics)

    # para
    seed_split      = 17
    reserved_family = "S"
    R               = 2000
    feature_type    = "both"

    folder      = create_folder()
    file_output = f"{folder}/txt-data-statistics.txt"
    data_input  = "data.csv"
    data_output = f"{folder}/data.pt"

    # data : create
    if True:
        print("data (create)")
        data_create(R=R, feature_type=feature_type, input_file=data_input, output_file=data_output, alt=False)

    # data : split
    para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed_split, "reserved_family": reserved_family}

    train_set, valid_set, test_set = data_split(para_split, data_output)

    # results
    results_split    = save_split(train_set, valid_set, test_set)
    results_families = save_families_dist(train_set, valid_set, test_set)
    results_content  = save_spliting_content(train_set, valid_set, test_set)

    # save results
    with open(file_output, "w") as f:

        # para
        f.write("OBJ             = Dataset Statistics\n")
        f.write(f"seed_split      = {seed_split}\n")
        f.write(f"reserved_family = {reserved_family}\n")
        f.write(f"R               = {R}\n")
        f.write(f"feature_type    = {feature_type}\n")
        f.write(f"para_split      = {para_split}\n")

        # splitting
        f.write("\n\nDATA SPLITTING\n")
        f.write(f"{'Set':<12}, {'Solvable':<10}, {'Non-solvable':<14}, {'Total':<8}, {'Solvable %':<12}, {'Non-solvable %':<16}, {'Total %':<10}\n")

        for name, p, q, n, pct_p, pct_q, pct_n in results_split:
            f.write(f"{name:<12}, {p:<10}, {q:<14}, {n:<8}, {pct_p:<12.4f}, {pct_q:<16.4f}, {pct_n:<10.4f}\n")

        # families
        f.write("\n\nGROUP FAMILY DISTRIBUTION\n")
        f.write(f"{'Family':<36}, {'Train':<10}, {'Valid':<10}, {'Test':<10}, {'Total':<10}\n")

        for name, a, b, c, total in results_families:
            f.write(f"{name:<36}, {a:<10}, {b:<10}, {c:<10}, {total:<10}\n")

        # content
        f.write("\n\nSPLITTING CONTENT\n")

        for name, groups in results_content:
            f.write(f"\n{name}\n")
            f.write(groups + "\n")

if (0): # duplicates

    # para
    folder      = create_folder()
    file_output = f"{folder}/txt-duplicates.txt"
    data_input  = "data.csv"

    # data
    df = pd.read_csv(data_input)

    duplicates = df[df.duplicated(subset="group", keep=False)]

    # results
    N = duplicates["group"].nunique()

    results = duplicates.sort_values("group").to_string(index=False)

    print("Duplicate groups:", N)
    print(results)

    # save results
    with open(file_output, "w") as f:

        f.write("OBJ = Duplicate Groups\n")
        f.write(f"Total groups     = {len(df)}\n")
        f.write(f"Duplicate groups = {N}\n")
        f.write(f"Duplicate rows   = {len(duplicates)}\n")

        f.write("\n\nDUPLICATES\n")
        f.write(results + "\n")

if (0): # average

    # para
    families = ["S", "A"]
    epochs   = [5, 10, 20]

    folder      = create_folder()
    file_input  = "table_huge.txt"
    file_output = f"{folder}/txt-average.txt"

    # data
    rows = []

    with open(file_input, "r") as f:

        for line in f:

            p = [x.strip() for x in line.split(",")]

            if len(p) == 7 and p[0] in families:
                rows.append({"Family": p[0], "Epochs": int(p[4]), "BA": float(p[5].split("+-")[0]), "AUC": float(p[6].split("+-")[0])})

    # results
    results = []

    for family in families:

        for ep in epochs:

            values = [r for r in rows if r["Family"] == family and r["Epochs"] == ep]

            ba  = np.mean([r["BA"] for r in values])
            auc = np.mean([r["AUC"] for r in values])

            results.append((family, ep, ba, auc))

    # save results
    with open(file_output, "w") as f:

        f.write("OBJ = Average BA and AUC\n")
        f.write(f"families = {families}\n")
        f.write(f"epochs   = {epochs}\n")

        f.write("\n\nRESULTS\n")
        f.write(f"{'Family':<10}, {'Epochs':<10}, {'Mean BA':<12}, {'Mean AUC':<12}\n")

        for family, ep, ba, auc in results:
            f.write(f"{family:<10}, {ep:<10}, {ba:<12.4f}, {auc:<12.4f}\n")

if (0): # combine images

    # para
    figsize = (14, 5)
    dpi     = 300

    folder = create_folder()

    configs = [
        ("S_roc_gnn.png", "A_roc_gnn.png", f"{folder}/ROC_combined.png"),
        ("S_score_distributions.png", "A_score_distributions.png", f"{folder}/Scores_combined.png"),
        ("S_learning_curves.png", "A_learning_curves.png", f"{folder}/Learning_combined.png")
    ]

    def combine_figures(file_S, file_A, file_output):

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        for ax, filename, label in zip(axes, [file_S, file_A], ["(a) S-reserved", "(b) A-reserved"]):

            img = plt.imread(filename)

            ax.imshow(img)
            ax.set_title(label)
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(file_output, dpi=dpi, bbox_inches="tight")
        plt.close()

    # save figures
    for file_S, file_A, file_output in configs:
        combine_figures(file_S, file_A, file_output)



if winsound is not None: winsound.Beep(5000, 100)


