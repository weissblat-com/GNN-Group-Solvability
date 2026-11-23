
'''
------------------------------------------------------------
TOPIC
------------------------------------------------------------
Learning solvability : H --> Solvable 
 

      




------------------------------------------------------------
'''


import os 
os.system('cls')
import sys 
from itertools import product
from collections import deque 
import torch
import random 
import numpy as np 
import re 
from copy import deepcopy
import winsound
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data
import networkx as nx
import matplotlib.pyplot as plt
import random
import re
from collections import Counter
import pickle
from torch.nn import Linear
import pandas as pd
import glob
from datetime import datetime
from pathlib import Path
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
import textwrap
import shutil
from torch_geometric.nn import global_max_pool
from sklearn.metrics import balanced_accuracy_score
from scipy.stats import t
import csv
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from sklearn.tree           import DecisionTreeClassifier
from sklearn.ensemble       import RandomForestClassifier
from sklearn.linear_model   import LogisticRegression
from torch_geometric.nn import (
    GCNConv, GINConv, SAGEConv,
    global_mean_pool, global_max_pool, global_add_pool
)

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


# model 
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


# train/valid/test 
# ---------------------------------------------------------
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

def valid(valid_set, save=True):

    results = []

    # Loop over saved models
    for filename in sorted(os.listdir("models")):

        # model (load) 
        model = torch.load(f"models/{filename}", weights_only=False)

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

    # Save results
    if (save): 
        title = 'valid' 
        with open("results.txt", "a") as f:
            f.write(f"\n\n{title}\n")
            f.write("-" * 30 + "\n")
            f.write(f"{'Model':<12}, {'Architecture':<18}, {'Epochs':<10}, {'Rate':<10}, {'BA':<10}, {'AUC':<10}\n")
            for name, arch, epochs, rate, ba, auc in results:
                f.write(f"{name:<12}, {str(arch):<18}, {epochs:<10}, {rate:<10}, {ba:<10.4f}, {auc:<10.4f}\n")

    # best model (return) 
    best_model = max(results, key=lambda x: x[4])
    return torch.load(f"models/{best_model[0]}", weights_only=False)

def test(model, test_set, title='test', threshold=0.5, save=True):

    # scores 
    auc, cm = scores_gnn(model, test_set, threshold)
    tn, fp, fn, tp = cm.ravel()
    ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp)) if (tp + fn) > 0 and (tn + fp) > 0 else np.nan

    results = { "title": title,
                "TP": int(tp),"FN": int(fn),"TN": int(tn),"FP": int(fp),
                "BA": float(ba),
                "AUC": float(auc)}

    if (save): 
        arch = (model.input_dim, model.hidden_dim, model.gnn_output_dim)
        with open("results.txt", "a") as f:
            f.write(f"\n\n{title}\n")
            f.write("-" * 30 + "\n")
            f.write(f"{'Architecture':<18}, {'TP':<8}, {'FN':<8}, {'TN':<8}, {'FP':<8}, {'BA':<8}, {'AUC':<8}\n")
            f.write(f"{str(arch):<18}, {tp:<8}, {fn:<8}, {tn:<8}, {fp:<8}, {ba:<8.4f}, {auc:<8.4f}\n")

    return results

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

# ---------------------------------------------------------
def train_models(experiments, train_set, seed, model_type):   
    
        # max index 
        os.makedirs("models", exist_ok=True)
        indices = [int(m.group(1)) for f in os.listdir("models") if (m := re.fullmatch(r"model(\d+)\.pt", f))]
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
            torch.save(model, f"models/model{i}.pt")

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

    with open("results.txt", "a") as f:
        f.write("\n\nERROR ANALYSIS\n")
        f.write("-" * 55 + "\n")
        f.write(f"{'Group':<18}, {'True':<8}, {'Pred':<8}, {'Prob':<10}\n")

        for group, label, pred, prob in errors:
            f.write(f"{group:<18}, {label:<8}, {pred:<8}, {prob:<10.4f}\n")

    return errors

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

    title = 'cross-validation (5 folds)'
    with open("results.txt", "a") as f:
        f.write(f"\n\n{title}\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'Fold':<8} {'BA':<12} {'AUC':<12}\n")

        for fold, ba, auc in results:
            f.write(f"{fold:<8} {ba:<12.4f} {auc:<12.4f}\n")

        means = np.mean([row[1:] for row in results], axis=0)
        f.write("-" * 35 + "\n")
        f.write(f"{'Mean':<8} {means[0]:<12.4f} {means[1]:<12.4f}\n")

# compare 
# ---------------------------------------------------------
def compare_gnn_lr_dt_rf(gnn_model, lr_model, dt_model, rf_model, test_set, save=True):

    # GNN
    gnn_auc, gnn_cm = scores_gnn(gnn_model, test_set)
    tn, fp, fn, tp = gnn_cm.ravel()
    gnn_ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
    
    
    # TODO : changed 2026-11-23
    # X_test, y_true = lr_features(test_set)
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
    # Scores
    dt_auc, dt_cm = scores_others(y_true, y_pred, y_prob)
    tn, fp, fn, tp = dt_cm.ravel()
    dt_ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

    # RF
    X_test, y_true = lr_features(test_set)
    y_pred = rf_model.predict(X_test)
    y_prob = rf_model.predict_proba(X_test)[:, 1]
    # Scores
    rf_auc, rf_cm = scores_others(y_true, y_pred, y_prob)
    tn, fp, fn, tp = rf_cm.ravel()
    rf_ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))

    # Save results
    if save:
        with open("results.txt", "a") as f:
            f.write("\n\nGNN vs LR vs DT vs RF (Test)\n")
            f.write("-" * 75 + "\n")
            f.write(f"{'Model':<12} {'TP':<6} {'FN':<6} {'TN':<6} {'FP':<6} {'BA':<8} {'AUC':<8}\n")
            for name, auc, ba, cm in [
                ("GNN", gnn_auc, gnn_ba, gnn_cm),
                ("LR",  lr_auc,  lr_ba,  lr_cm),
                ("DT",  dt_auc,  dt_ba,  dt_cm),
                ("RF",  rf_auc,  rf_ba,  rf_cm)
            ]:
                tn, fp, fn, tp = cm.ravel()
                f.write(f"{name:<12} {tp:<6} {fn:<6} {tn:<6} {fp:<6} {ba:<8.4f} {auc:<8.4f}\n")

    return gnn_ba, gnn_auc, lr_ba, lr_auc, dt_ba, dt_auc, rf_ba, rf_auc

# data 
# ---------------------------------------------------------
def data_create(R, feature_type="both",
                input_file="data1.csv",
                output_file="data2.pt",
                alt = False):


    ''' data1.csv (name,label) --> data2.pt (name,label,graph) '''


    # 1. Load CSV  (data1.csv)
    # 2. Construct Cayley graphs
    # 3. Convert graphs to PyTorch Geometric
    # 4. Create & save (data2.pt)
    
    # Load CSV
    # df = pd.read_csv("data1.csv", usecols=["group", "solvable"])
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
        pattern = rf"(?:^|x){re.escape(reserved_family)}\d+(?:x|$)"
        reserved = [row for row in data2 if re.search(pattern, row[0])]
        remaining = [row for row in data2 if not re.search(pattern, row[0])]

        # reserved  = [row for row in data2 if re.search(r"(?:^|x)A\d+(?:x|$)", row[0])]
        # remaining = [row for row in data2 if not re.search(r"(?:^|x)A\d+(?:x|$)", row[0])]
        # reserved    = [row for row in data2 if row[0].startswith(reserved_family)]
        # remaining   = [row for row in data2 if not row[0].startswith(reserved_family)]
        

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

# save & print 
# ---------------------------------------------------------
def save_split(train_set, valid_set, test_set):

    # save location 
    filename="results.txt"

    sets = [("Train", train_set), ("Valid", valid_set), ("Test", test_set)]
    total = sum(len(s) for _, s in sets)
    total_p = sum(label == 1 for _, s in sets for _, label, _ in s)

    title = 'data'
    with open(filename, "a") as f:

        f.write(f"\n\n{title}\n")
        f.write("-" * 30 + "\n")
        f.write(f"{'Split':<10}, {'Positive':<18}, {'Negative':<18}, {'Total':<18}\n")

        for name, dataset in sets + [("Total", train_set + valid_set + test_set)]:
            n = len(dataset)
            p = sum(label == 1 for _, label, _ in dataset)
            q = n - p
            f.write(f"{name:<10}, {f'{p} ({100*p/n:.1f}%)':<18}, {f'{q} ({100*q/n:.1f}%)':<18}, {f'{n} ({100*n/total:.1f}%)':<18}\n")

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

    with open("results.txt", "a") as f:
        f.write("\n\nFamily distribution\n")
        f.write("-" * 95 + "\n")
        f.write(f"{'Family':<36}{'Train':>10}{'Valid':>10}{'Test':>10}{'Total':>10}\n")

        for key, name in families.items():
            a = count(train_set, key)
            b = count(valid_set, key)
            c = count(test_set, key)

            f.write(f"{name:<36}{a:>10}{b:>10}{c:>10}{a+b+c:>10}\n")

        f.write("-" * 95 + "\n")
        f.write(f"{'Total':<36}{len(train_set):>10}{len(valid_set):>10}"
                f"{len(test_set):>10}{len(train_set)+len(valid_set)+len(test_set):>10}\n")

def save_spliting_content(train_set, valid_set, test_set):

    with open("results.txt", "a") as f:
        for name, dataset in [
            ("Train", train_set),
            ("Validation", valid_set),
            ("Test", test_set)
        ]:
            f.write(f"\n{name}\n")
            f.write("-" * 40 + "\n")

            groups = ", ".join(row[0] for row in dataset)
            f.write(textwrap.fill(groups, width=100, break_long_words=False) + "\n\n")


# referee 
# ---------------------------------------------------------
def learning_curves(model, train_set, valid_set, epochs, rate):

    device = next(model.parameters()).device

    n0 = sum(label == 0 for _, label, _ in train_set)
    n1 = sum(label == 1 for _, label, _ in train_set)

    weights = torch.tensor(
        [len(train_set)/(2*n0), len(train_set)/(2*n1)],
        dtype=torch.float, device=device
    )

    loss_func = torch.nn.CrossEntropyLoss(
        weight=weights, reduction="sum"
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)

    train_losses, valid_losses = [], []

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

    plt.figure()
    plt.plot(range(1, epochs+1), train_losses, label="Train")
    plt.plot(range(1, epochs+1), valid_losses, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("learning_curves.png", dpi=300)
    plt.close()

    return train_losses, valid_losses

def plot_roc_gnn(model, test_set):
    from sklearn.metrics import roc_curve, roc_auc_score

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

    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig("roc_gnn.png", dpi=300)
    plt.close()

def plot_score_distributions(model, test_set):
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

    plt.figure()
    plt.hist(y_score[y_true == 0], bins=20, alpha=0.6,
             label="Non-solvable")
    plt.hist(y_score[y_true == 1], bins=20, alpha=0.6,
             label="Solvable")

    plt.xlabel("Predicted Probability of Solvability")
    plt.ylabel("Number of Groups")
    plt.legend()
    plt.tight_layout()
    plt.savefig("score_distributions.png", dpi=300)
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





# single-seed (pipelines) 
# ---------------------------------------------------------
if (0): # data : create 
    data_create(R=1000, alt=False)   # True False (orig. gen.set or altern.)

    # ablation 
    # data_create(R=1000, feature_type="degree")
    # data_create(R=1000, feature_type="distance")
    # data_create(R=1000, feature_type="constant")

if (0): # single-seed : test 
    
    family      = 'A' 
    seed        = 17  
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
    train_set, valid_set, test_set = data_split(para_split, "data2.pt") 
    with open("results.txt", "a") as f: f.write(f"\nfamily    = {family}\n") ; f.write(f"seed      = {seed}")
    
    # models (erase)
    shutil.rmtree("models", ignore_errors=True)
    os.makedirs("models", exist_ok=True)

    # model & arch 
    model_type  = GroupGCN 
    dim_input   = 2 # train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    train_models(experiments,train_set, seed=3, model_type=model_type)      # train 
    gnn_model = valid(valid_set, save=True)                                 # validation --> best GNN  
    test(gnn_model, test_set, "Combined")                                   # test     
    error_analysis(gnn_model, test_set)                                     # error analysis  

if (0): # single-seed : baseline-models 
  
    # data 
    family      = 'A' 
    seed        = 17 
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
    train_set, valid_set, test_set = data_split(para_split, "data2.pt") 

    # model & arch 
    model_type  = GroupGCN 
    dim_input   = train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    # models (erase)
    shutil.rmtree("models", ignore_errors=True)
    os.makedirs("models", exist_ok=True)

    # GNN 
    train_models(experiments,train_set, seed=3, model_type=model_type)   # train 
    gnn_model = valid(valid_set, save=False)                             # validation --> best GNN  

    # TODO : changed in 2026-11-23 
    # LR, DT, RF 
    #X_train, y_train = lr_features(train_set)
    #lr_model = LogisticRegression(max_iter=1000)
    #lr_model.fit(X_train, y_train)
    # LR: log-transformed group order
    X_train_lr, y_train = lr_features(train_set, log_order=True)
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train_lr, y_train)
    # DT and RF: original features
    X_train, y_train = lr_features(train_set)

    dt_model = DecisionTreeClassifier(max_depth=3, random_state=0)        
    dt_model.fit(X_train, y_train)
    rf_model = RandomForestClassifier(n_estimators=100, random_state=0)
    rf_model.fit(X_train, y_train)

    with open("results.txt", "a") as f: f.write(f"\nfamily     = {family}\n") ; f.write(f"seed       = {seed}")
    compare_gnn_lr_dt_rf(gnn_model, lr_model, dt_model, rf_model, test_set, save=True)
    
if (0): # single-seed : cross-validation

    family      = 'A' 
    seed        = 17  
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
    train_set, valid_set, test_set = data_split(para_split, "data2.pt") 
    with open("results.txt", "a") as f: f.write(f"\nfamily     = {family}\n") ; f.write(f"seed       = {seed}")
    
    # models (erase)
    shutil.rmtree("models", ignore_errors=True)
    os.makedirs("models", exist_ok=True)

    # model & arch 
    model_type  = GroupGCN 
    dim_input   = train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    train_models(experiments,train_set, seed=3, model_type=model_type)      # train 
    gnn_model = valid(valid_set, save=False)                                 # validation --> best GNN  
    cross_validation(gnn_model, train_set, valid_set)      

if (0): # single-seed : reserved/non-reserved test-set   

    # data 
    family      = 'S' 
    seed        = 17  # splitting 
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
    train_set, valid_set, test_set = data_split(para_split, "data2.pt") 
    
    # test-set (reserved & non-reserved) 
    test_reserved = [item for item in test_set if any(re.fullmatch(rf"{family}\d+", part) for part in item[0].split("x"))]
    test_non_reserved = [item for item in test_set if not any(re.fullmatch(rf"{family}\d+", part) for part in item[0].split("x"))]

    # model & arch 
    model_type  = GroupGCN 
    dim_input   = train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    # models (erase)
    shutil.rmtree("models", ignore_errors=True)
    os.makedirs("models", exist_ok=True)

    train_models(experiments,train_set, seed=3, model_type=model_type)   # train 
    gnn_model = valid(valid_set,save=False)                              # validation --> best GNN 

    # results 
    R1 = test(gnn_model, test_set,           "Combined",           save=False)
    R2 = test(gnn_model, test_reserved,      f"{family}-reserved", save=False)
    R3 = test(gnn_model, test_non_reserved, "Non-reserved",        save=False)

    # save 
    with open("results.txt", "a") as f:
        f.write(f"\nseed        = {seed}\n")
        f.write(f"family      = {family}\n\n")
        f.write(f"{'Title':<18}  {'TP':>6}  {'FN':>6}  {'TN':>6}  {'FP':>6}  {'BA':>8}  {'AUC':>8}\n")
        f.write("-" * 70 + "\n")
        for R in (R1, R2, R3):
            f.write(f"{R['title']:<18}  {R['TP']:>6}  {R['FN']:>6}  {R['TN']:>6}  {R['FP']:>6}  {R['BA']:>8.4f}  {R['AUC']:>8.4f}\n")

if (0): # signle-seed : best-threshold 

    # data 
    family      = 'S' 
    seed        = 17  # for splitting 
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
    train_set, valid_set, test_set = data_split(para_split, "data2.pt") 

    # model & arch 
    model_type  = GroupGCN 
    dim_input   = train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    # models (erase)
    shutil.rmtree("models", ignore_errors=True)
    os.makedirs("models", exist_ok=True)

    train_models(experiments,train_set, seed=3, model_type=model_type)      # train 
    gnn_model = valid(valid_set, save=False)                                # validation --> best GNN 

    # best threshold 
    threshold = best_threshold(gnn_model, test_set)
    with open("results.txt", "a") as f:
        f.write(f"\nfamily      = {family}\n")
        f.write(f"seed        = {seed}\n")
        f.write(f"threshold   = {threshold:.4f}")
    test(gnn_model, test_set, "Combined", threshold)

if (0): # single-seed : splitting-data 

    family      = 'A' 
    seed        = 17  # for splitting 
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
    train_set, valid_set, test_set = data_split(para_split, "data2.pt") 
    with open("results.txt", "a") as f: f.write(f"\nfamily    = {family}\n") ; f.write(f"seed      = {seed}")
    
    save_split(train_set,valid_set,test_set)              # save (valid/train/test)
    save_families_dist(train_set, valid_set, test_set)    # save (groups distribution) 
    save_spliting_content(train_set, valid_set, test_set) # save (spliting content)  

if (0): # single-seed : ablation : feature-vector 

    # para 
    family      = 'A' 
    seed        = 17 
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
    features    = ["both","distance","degree","constant"]     # both|distance|degree|constant

    results = []
    for feature in features:  
        print(f"feature = {feature}")   

        # data 
        data_create(R=1000, feature_type=feature)
        train_set, valid_set, test_set = data_split(para_split, "data2.pt") 

        # model & arch 
        model_type  = GroupGCN 
        dim_input   = train_set[0][2].x.shape[1]
        experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

        # models (erase)
        shutil.rmtree("models", ignore_errors=True)
        os.makedirs("models", exist_ok=True)

        # train & test 
        train_models(experiments,train_set, seed=3, model_type=model_type)  # train 
        gnn_model   = valid(valid_set, save=False)                          # validation --> best GNN 
        result      = test(gnn_model, test_set, "Combined", save=False) 
        results.append(result)

    # save 
    with open("results.txt", "a") as f:
        f.write(f"\n{'family':<12}= {family}\n")
        f.write(f"{'seed':<12}= {seed}\n")
        f.write(f"{'Ablation':<12}= feature-vector\n")
        f.write(f"{'Feature':<12}, {'TP':>6}, {'FN':>6}, {'TN':>6}, {'FP':>6}, {'BA':>8}, {'AUC':>8}\n")
        f.write("-" * 65 + "\n")
        for feature, R in zip(features, results):
            f.write(f"{feature:<12}, {R['TP']:>6}, {R['FN']:>6}, {R['TN']:>6}, {R['FP']:>6}, {R['BA']:>8.4f}, {R['AUC']:>8.4f}\n")

if (0): # single-seed : ablation : Direct-Product percentage 


    ''' Referee 2 — Comment 1 (Page 5). '''

    # para 
    families    = ['S','A']         # ['S','A']
    percentages = [1.00]   # [0.5,0.75,1.00]     # perc. of direct-products 
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]

    fileName_csv = "data1_new.csv"
    fileName_pt  = "data1_new.pt"

    results = [] 
    for family in families: 
        for percentage in percentages: 
    
            # data_new.csv 
            # ---------------------------------------------------------
            # data (upload)
            with open("data1.csv", newline="") as f: reader = csv.DictReader(f) ; fields = reader.fieldnames ; data = list(reader)
            dp      = [row for row in data if "x" in row["group"]]      # list ; DP groups 
            other   = [row for row in data if "x" not in row["group"]]  # list ; all other groups 
            random.seed(17)
            direct_products = random.sample(dp, int(len(dp) * percentage))
            selected = {row["group"] for row in direct_products}
            data_new = [row for row in data if "x" not in row["group"] or row["group"] in selected]
            with open(fileName_csv, "w", newline="") as f: writer = csv.DictWriter(f, fieldnames=fields) ; writer.writeheader() ; writer.writerows(data_new)

            # data_new.csv --> data_new.pt   
            # ----------------------------------------------------      
            data_create(R = 1000,input_file=fileName_csv,output_file=fileName_pt)

            # split (data_new.pt)  
            # ---------------------------------------------------- 
            seed        = 17 
            para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
            train_set, valid_set, test_set = data_split(para_split, fileName_pt) 
            
            # models (erase)
            shutil.rmtree("models", ignore_errors=True)
            os.makedirs("models", exist_ok=True)

            # model : train, valid, test  
            model_type  = GroupGCN 
            train_models(experiments,train_set, seed=3, model_type=model_type)            # train 
            gnn_model = valid(valid_set, save=False)  
            result = test(gnn_model, test_set, "Combined", save=False)

            # TODO : added in 2026-11-23 : Misclassified direct-product groups
            gnn_model.eval()
            device = next(gnn_model.parameters()).device
            with torch.no_grad():
                with open("results.txt", "a") as f:
                    f.write(f"\nMisclassified Direct Products: {family}, {percentage:.2f}\n")
                    f.write("Group, True, Predicted, Probability\n")
                    for group, label, data in test_set:
                        if "x" not in group:continue
                        data = data.to(device)
                        batch = torch.zeros(data.x.size(0), dtype=torch.long, device=device)
                        logits = gnn_model(data.x, data.edge_index, batch)
                        prob = torch.softmax(logits, dim=1)[0, 1].item()
                        pred = int(prob >= 0.5)
                        if pred != int(label):
                            f.write(f"{group}, {label}, {pred}, {prob:.4f}\n")



            # variables (add)  
            n_train       = len(train_set)
            n_valid       = len(valid_set)
            n_test        = len(test_set)
            dp_proportion = len(direct_products) / len(data_new)
            results.append((family, percentage, n_train, n_valid, n_test, dp_proportion, result))

    # save
    headers     = ["Family", "DP retained", "Train", "Valid", "Test",
            "DP proportion", "TP", "FN", "TN", "FP", "BA", "AUC"]
    widths      = [6, 11, 5, 5, 5, 13, 3, 3, 3, 3, 6, 6]
    header_line = ", ".join(f"{h:<{w}}" for h, w in zip(headers, widths))
    with open("results.txt", "a") as f:
        f.write("\n")
        f.write(f"families    = {families}\n")
        f.write("Ablation    = Direct-Product percentage\n")
        f.write(header_line + "\n")
        f.write("-" * len(header_line) + "\n")
        for family, p, tr, va, te, dp, r in results:
            values = [family, f"{p:.2f}", tr, va, te, f"{dp:.4f}",
                    r["TP"], r["FN"], r["TN"], r["FP"],
                    f'{r["BA"]:.4f}', f'{r["AUC"]:.4f}']
            f.write(", ".join(f"{str(v):<{w}}" for v, w in zip(values, widths)) + "\n")

if (0): # single-seed : ablation : GNN-type, num-layers, pooling-method 

    ''' A single-seed experiment (seed 17) 
        testing diff configurations (GNN-type, num-of-layers, pooling-method) '''

    # models  : GCN, GIN, GraphSAGE 
    # layers  : 1, 2, 3. 
    # pooling : Mean, Max, Sum. 
        
    experiments = [ ("GCN", 1, "mean"),("GCN", 1, "max") ,("GCN", 1, "sum"),
                    ("GCN", 2, "mean"),("GCN", 2, "max"),("GCN", 2, "sum"),
                    ("GCN", 3, "mean"),("GCN", 3, "max"),("GCN", 3, "sum"),

                    ("GIN", 1, "mean"),("GIN", 1, "max"),("GIN", 1, "sum"),
                    ("GIN", 2, "mean"),("GIN", 2, "max"),("GIN", 2, "sum"),
                    ("GIN", 3, "mean"),("GIN", 3, "max"),("GIN", 3, "sum"),

                    ("SAGE", 1, "mean"),("SAGE", 1, "max"),("SAGE", 1, "sum"),
                    ("SAGE", 2, "mean"),("SAGE", 2, "max"),("SAGE", 2, "sum"),
                    ("SAGE", 3, "mean"),("SAGE", 3, "max"),("SAGE", 3, "sum"),
                    ]
    families    = ['S', 'A']
    seed        = 17

    results   = [] 
    for family in families:

        # data 
        para_split = {"ratios": (0.5, 0.2, 0.3),"seed": seed,"reserved_family": family}
        train_set, valid_set, test_set = data_split(para_split, "data2.pt")

        # loop 
        for arch, layers, pooling in experiments:

            print(f"\n{family},{arch},{layers},{pooling}")
            set_seed(seed)

            # models (erase)
            shutil.rmtree("models", ignore_errors=True)
            os.makedirs("models", exist_ok=True)

            # create & train & test 
            dim_input = train_set[0][2].x.shape[1]
            model = GroupGCN_Ablation(dim_input=dim_input,dim_hidden=32,dim_output=32,num_layers=layers,pooling=pooling,architecture=arch)
            model = train(model, train_set, epochs=10, rate=0.005)
            result = test(model,test_set,title=f"{family} | {arch} | {layers} layers | {pooling}",threshold=0.5, save=False)
            results.append(result) 

    # save             
    with open("results.txt", "a") as f:
        f.write("OBJ       = Ablation : GNN-type, num-layers, pooling-method\n")
        f.write(f"family    = {families}\n")
        f.write(f"seed      = {seed}\n")
        f.write(f"{'Family,':<9}{'Model,':<10}{'Layers,':<9}{'Pooling,':<10}{'TP,':<6}{'FN,':<6}{'TN,':<6}{'FP,':<6}{'BA,':<10}AUC\n")
        f.write("-" * 75 + "\n")
        for r in results:
            family, arch, layers, pooling = r["title"].split(" | ")
            layers = layers.split()[0]
            f.write(
                f"{family+',':<9}{arch+',':<10}{layers+',':<9}{pooling+',':<10}"
                f"{str(r['TP'])+',':<6}{str(r['FN'])+',':<6}"
                f"{str(r['TN'])+',':<6}{str(r['FP'])+',':<6}"
                f"{f'{r['BA']:.4f},':<10}{r['AUC']:.4f}\n"
            )        


# multi-seed (pipelines) 
# ---------------------------------------------------------
if (0): # multi-seed : ablation : Hyperparameter Sensitivity-Analysis

    ''' For each hyperparameter-configuration, 
        compute BA and AUC for each seed, 
        then calculate their means andstds (over seeds) '''
    
    # models          : GCN
    # GCN layers      : 1, 2, 3 (covered by Table 17) 
    # dim hidden      : 16, 32, 64.
    # Learning rate   : 0.001, 0.005, 0.01.
    # epochs          : 5,10,20 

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
    
    seeds       = [17,18,19,20,21] 
    families    = ['S','A']

    results  = []
    for family in families:

        # data
        for seed in seeds:

            set_seed(seed) 

            # data
            para_split = {"ratios": (0.5, 0.2, 0.3),"seed": seed,"reserved_family": family}
            train_set, valid_set, test_set = data_split(para_split, "data2.pt")

            for arch, dim, rate, epochs in experiments:
                print(f"\n{family},{seed},{arch},{dim},{rate}, {epochs}")
                set_seed(seed)
        
                # models (erase)
                shutil.rmtree("models", ignore_errors=True)
                os.makedirs("models", exist_ok=True)

                # model : create & train & test 
                model    = GroupGCN(dim_input=2,dim_hidden=dim,dim_output=32)
                model    = train(model, train_set, epochs=epochs, rate=rate)
                result   = test(model, test_set,title=f"{family} | {arch} | {dim} | {rate}",threshold=0.5,save=False)

                # results (add) 
                result.update({"Family": family, "arch": arch, "Hidden dim": dim,"Learning rate": rate, "Epochs": epochs})
                results.append(result)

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

            # averages 
            BA_mean     = np.mean([r["BA"] for r in values])
            BA_std      = np.std([r["BA"] for r in values], ddof=1)
            AUC_mean    = np.mean([r["AUC"] for r in values])
            AUC_std     = np.std([r["AUC"] for r in values], ddof=1)

            summary.append({
                "Family": family,
                "arch": arch,
                "dim": dim,
                "rate": rate,
                "epochs": epochs,
                "BA_mean"   : BA_mean,
                "BA_std"    : BA_std,
                "AUC_mean"  : AUC_mean,
                "AUC_std"   : AUC_std
            })

    # save
    with open("results.txt", "a") as f:
        f.write("\n\nOBJ      = Hyperparameter-Sensitivity-Analysis\n")
        f.write(f"seeds    = {seeds}\n")
        f.write(f"families = {families}\n")
        f.write(f"{'Family,':<9}{'Model,':<9}{'Hidden dim,':<13}{'Learning rate,':<17}{'Epochs,':<10}{'BA (mean +- std),':<24}AUC (mean +- std)\n")
        f.write("-" * 106 + "\n")
        for r in summary:
            ba = f"{r['BA_mean']:.4f} +- {r['BA_std']:.4f},"
            auc = f"{r['AUC_mean']:.4f} +- {r['AUC_std']:.4f}"
            f.write(f"{r['Family'] + ',':<9}{r['arch'] + ',':<9}{str(r['dim']) + ',':<13}{str(r['rate']) + ',':<17}{str(r['epochs']) + ',':<10}{ba:<24}{auc}\n")

if (0): # multi-seed : significance 

    # para 
    model_type      = GroupGCN
    experiments     = [((2, 32, 32), 10, 0.005),((2, 32, 32), 5,  0.005)]
    seedsGNN        = list(range(40))
    reserved_family = "A"  # S A 

    
    results              = []   # BAs & AUCs 
    D_lr                 = []   # differences 
    D_dt                 = [] 
    D_rf                 = [] 
    results_reserved     = []
    results_non_reserved = []
    cm_reserved          = []
    cm_non_reserved      = []
    sizes_reserved       = []
    sizes_non_reserved   = []
    for seed in seedsGNN:

        print(f"\nSeed: {seed}")

        # data (splitting)
        para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": reserved_family}
        train_set, valid_set, test_set = data_split(para_split, "data2.pt")

        # new addition (referre)  
        test_reserved = [item for item in test_set if any(re.fullmatch(rf"{reserved_family}\d+", part) for part in item[0].split("x"))]
        test_non_reserved = [item for item in test_set if not any(re.fullmatch(rf"{reserved_family}\d+", part) for part in item[0].split("x"))]
        
        # models (erase)
        shutil.rmtree("models", ignore_errors=True)
        os.makedirs("models", exist_ok=True)

        # GNN
        train_models(experiments, train_set, seed=3, model_type=model_type)
        gnn_model = valid(valid_set, save=False)

        # GNN (model para) 
        epochs = gnn_model.epochs
        arch   = (gnn_model.conv1.in_channels, gnn_model.conv1.out_channels, gnn_model.conv2.out_channels)

        # LR, DT, RF 
        X_train, y_train = lr_features(train_set)
        lr_model = LogisticRegression(max_iter=1000)
        lr_model.fit(X_train, y_train)            
        dt_model = DecisionTreeClassifier(max_depth=3, random_state=0)        
        dt_model.fit(X_train, y_train)
        rf_model = RandomForestClassifier(n_estimators=100, random_state=0)
        rf_model.fit(X_train, y_train)

        # scores (BA & AUC) 
        gnn_ba, gnn_auc, lr_ba, lr_auc, dt_ba, dt_auc, rf_ba, rf_auc = compare_gnn_lr_dt_rf(gnn_model, lr_model, dt_model, rf_model, test_set, save=False)
        results.append([gnn_ba, lr_ba, dt_ba, rf_ba, gnn_auc, lr_auc, dt_auc, rf_auc])

        # GNN reserved
        auc_r, cm_r = scores_gnn(gnn_model, test_reserved)
        tn, fp, fn, tp = cm_r.ravel()
        ba_r = 0.5 * (tp / (tp + fn) + tn / (tn + fp)) if (tp + fn) and (tn + fp) else np.nan
        acc_r = (tp + tn) / cm_r.sum()
        results_reserved.append([ba_r, auc_r, acc_r])

        # GNN non-reserved
        auc_n, cm_n = scores_gnn(gnn_model, test_non_reserved)
        tn, fp, fn, tp = cm_n.ravel()
        ba_n = 0.5 * (tp / (tp + fn) + tn / (tn + fp)) if (tp + fn) and (tn + fp) else np.nan
        results_non_reserved.append([ba_n, auc_n])

        #  
        cm_reserved.append(cm_r.ravel())
        cm_non_reserved.append(cm_n.ravel())
        sizes_reserved.append(len(test_reserved))
        sizes_non_reserved.append(len(test_non_reserved))

        # differences (BA) 
        D_lr.append(gnn_ba - lr_ba)
        D_dt.append(gnn_ba - dt_ba)
        D_rf.append(gnn_ba - rf_ba)

        # print 
        print(f"Arch: {arch}, Epochs: {epochs}, GNN BA: {gnn_ba:.4f}, LR BA: {lr_ba:.4f}, DT BA: {dt_ba:.4f}, RF BA: {rf_ba:.4f}")

    # compute (mean, std, t-statistic, p-value) 
    significance = {}
    for name, D in [("LR", D_lr), ("DT", D_dt), ("RF", D_rf)]:
        mean = np.mean(D)
        std = np.std(D, ddof=1)
        t_stat = mean / (std / np.sqrt(len(D)))
        p_value = t.sf(t_stat, df=len(D) - 1)
        significance[name] = (mean, std, t_stat, p_value)


    # save (titles) 
    with open("results.txt", "a") as f:
        f.write(f"\n\n{'Reserved family':<18}: {reserved_family}\n")
        f.write(f"{'Model':<18}: {model_type.__name__}\n")
        f.write(f"{'Baselines':<18}: LR, DT, RF\n")
        f.write(f"{'Experiments':<18}: {experiments}\n")
        f.write(f"{'Evaluation':<18}: Multi-seed\n")
        f.write(f"{'Seeds':<18}: {seedsGNN}\n\n")
            
    # save (BAs & AUCs) 
    results = np.array(results)
    with open("results.txt", "a") as f:
        f.write("-" * 108 + "\n")
        f.write(f"{'Seed':<8} {'GNN BA':<12} {'LR BA':<12} {'DT BA':<12} {'RF BA':<12} {'GNN AUC':<12} {'LR AUC':<12} {'DT AUC':<12} {'RF AUC':<12}\n")
        for seed, row in zip(seedsGNN, results): f.write(f"{seed:<8} " + " ".join(f"{x:<12.4f}" for x in row) + "\n")
        f.write("-" * 108 + "\n")
        for name, row in [("Mean", results.mean(axis=0)), ("Std", results.std(axis=0))]:
            f.write(f"{name:<8} " + " ".join(f"{x:<12.4f}" for x in row) + "\n")

    # save (mean, std, t-statistic, p-value)  
    with open("results.txt", "a") as f:
        f.write(f"\n\n{'Baseline':<12}{'Mean':<12}{'STD':<12}{'t-stat':<12}{'p-value':<15}\n")
        f.write("-" * 60 + "\n")
        for name, (mean, std, t_stat, p_value) in significance.items():
            f.write(f"{name:<12}{mean:<12.4f}{std:<12.4f}{t_stat:<12.4f}{p_value:<15.6g}\n")

    # reserved & non-reserved
    with open("results.txt", "a") as f:
        for name, values, columns, cms, sizes in [
            ("Reserved", results_reserved, ["BA", "AUC", "Accuracy"], cm_reserved, sizes_reserved),
            ("Non-reserved", results_non_reserved, ["BA", "AUC"], cm_non_reserved, sizes_non_reserved)
        ]:
            arr = np.array(values)
            f.write(f"\n{name} GNN (40 seeds)\n")
            f.write(f"Test groups per seed: {min(sizes)}-{max(sizes)}\n")
            f.write(f"{'Metric':<12}{'Mean':<12}{'Std':<12}\n")
            f.write("-" * 36 + "\n")

            for j, column in enumerate(columns):
                v = arr[:, j]
                if np.all(np.isnan(v)):
                    f.write(f"{column:<12}{'N/A':<12}{'N/A':<12}\n")
                else:
                    f.write(f"{column:<12}{np.nanmean(v):<12.4f}{np.nanstd(v):<12.4f}\n")

            # Confusion matrix order: TN, FP, FN, TP
            cm_arr = np.array(cms)
            for j, label in enumerate(["TN", "FP", "FN", "TP"]):
                f.write(f"{label:<12}{cm_arr[:, j].mean():<12.4f}{cm_arr[:, j].std():<12.4f}\n")






if (1):  # single-seed : order >= 60 : A-reserved

    # Data
    family  = 'S'
    seed    = 17

    para_split = {"ratios": (0.5, 0.2, 0.3),"seed": seed,"reserved_family": family}

    # Use original generating sets (Protocol 0)
    train_set, valid_set, test_set = data_split(
        para_split, "data2.pt"
    )

    # Model
    model_type = GroupGCN
    dim_input = train_set[0][2].x.shape[1]

    experiments = [ ((dim_input, 32, 32), 10, 0.005),
                    ((dim_input, 32, 32), 5, 0.005)  ]

    # Train and validate
    shutil.rmtree("models", ignore_errors=True)
    os.makedirs("models", exist_ok=True)
    train_models(experiments, train_set,seed=3, model_type=model_type)
    gnn_model = valid(valid_set, save=False)

    # Filter test groups by order >= 60
    test_60 = [(group, label, data) for group, label, data in test_set if data.num_nodes >= 60]

    print("Solvable:", sum(int(label) == 1 for _, label, _ in test_60))
    print("Nonsolvable:", sum(int(label) == 0 for _, label, _ in test_60))
    print("A-reserved, order >= 60")
    print("Number of test groups:", len(test_60))

    # Evaluate
    test(gnn_model, test_60, f"{family}-reserved, order >= 60")



# referees 
# ----------------------------------------------------------
if (0): # single-seed : controlled-evaluation : Isomo-Controlled-Dataset Splitting   

    ''' Applying a signle-seed TEST-experiment in which 
        Isomorphic-Groups are in the SAME split (train, valid or test)
    '''

    
    # data 
    seed        = 17  # which seed to choose ? 
    family      = 'A' 
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}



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

    # helper 
    def data_split_iso_groups(para_split, file):

        ''' splits the data into train/validation/test 
            while keeping isomorphic groups together in the same split 
            and forcing the entire reserved family into the test set.'''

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

            pattern     = rf"(?:^|x){re.escape(reserved_family)}\d+(?:x|$)"
            reserved    = []
            remaining   = []
            for block in blocks:
                if any(re.search(pattern, row[0]) for row in block): reserved.append(block)
                else: remaining.append(block)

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


    train_set, valid_set, test_set = data_split_iso_groups(para_split, "data2.pt") 
    

    for name, dataset in [("Train", train_set),("Validation", valid_set),("Test", test_set)]:
        labels = [int(row[1]) for row in dataset]
        print(name, len(labels),"Solvable:", labels.count(1),"Non-solvable:", labels.count(0))
    
    
    splits = {"Train": {row[0] for row in train_set},"Validation": {row[0] for row in valid_set},"Test": {row[0] for row in test_set}}

    # Verify identified isomorphic groups
    for cls in ISO_CLASSES:
        locations = {split_name for split_name, names in splits.items() if any(g in names for g in cls)}
        assert len(locations) <= 1, f"Isomorphic leakage: {cls}"

    # Verify reserved-family groups
    pattern = rf"(?:^|x){re.escape(family)}\d+(?:x|$)"
    for split_name in ["Train", "Validation"]:
        assert not any(re.search(pattern, g) for g in splits[split_name]), f"Reserved group found in {split_name}"
    print("PASS: No identified isomorphic leakage.")
    print("PASS: All reserved-family groups are in Test.")


    # model & arch 
    model_type  = GroupGCN 
    dim_input   = train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    # models (erase)
    shutil.rmtree("models", ignore_errors=True)
    os.makedirs("models", exist_ok=True)

    train_models(experiments, train_set, seed=3, model_type=model_type)
    gnn_model = valid(valid_set, save=False)                          # validation --> best GNN 
    test(gnn_model, test_set, "Combined")






    
if (0): # Dataset Group Inventory and Labels



    # Number of Group, Order, Label blocks per row
    N = 3

    df = pd.read_csv("data1_orders.csv")
    df = df.iloc[:, :3]

    rows = []
    for i in range(0, len(df), N):
        row = []
        for j in range(N):
            if i + j < len(df):
                row.extend(df.iloc[i + j].tolist())
            else:
                row.extend(["", "", ""])
        rows.append(row)

    columns = ["Group", "Order", "Label"] * N
    table = pd.DataFrame(rows, columns=columns)

    table.to_csv("results.txt", mode="a", index=False, header=False)

if (0): # Training Robustness and Diagnostic Analysis  



    # Figure formatting
    plt.rcParams.update({
        'font.size': 14,
        'axes.titlesize': 16,
        'axes.labelsize': 15,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize': 13
    })

    # data 
    seed        = 17  # which seed to choose ? 
    family      = 'A' 
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
    train_set, valid_set, test_set = data_split(para_split, "data2.pt") 

    # model & arch 
    model_type  = GroupGCN 
    experiments = [((2, 32, 32), 10, 0.005), ((2, 32, 32), 5, 0.005)]

    # models (erase)
    shutil.rmtree("models", ignore_errors=True)
    os.makedirs("models", exist_ok=True)

    train_models(experiments,train_set, seed=3, model_type=model_type)            # train 
    gnn_model = valid(valid_set)                          # validation --> best GNN 
    test(gnn_model, test_set, "Original")
    
    plot_roc_gnn(gnn_model, test_set)
    plot_score_distributions(gnn_model, test_set)
    set_seed(3)
    model = GroupGCN(2, 32, 32)
    learning_curves(model, train_set, valid_set, epochs=20, rate=0.005)


    set_seed(3)
    model_es = GroupGCN(2, 32, 32)
    model_es = train_early_stopping(model_es, train_set, valid_set, epochs=50, rate=0.005, patience=5)
    test(model_es, test_set, "Early stopping")

if (0): # Multi-Seed Corrected Statistical Significance Analysis 

    # para 
    model_type      = GroupGCN
    experiments     = [((2, 32, 32), 10, 0.005),((2, 32, 32), 5,  0.005)]
    seedsGNN        = list(range(40))
    
    reserved_family = "A"  # S A 

    
    results = []   # BAs & AUCs 
    D_lr    = []   # differences 
    D_dt    = [] 
    D_rf    = [] 
    results_reserved = []
    results_non_reserved = []
    cm_reserved = []
    cm_non_reserved = []
    sizes_reserved = []
    sizes_non_reserved = []
    for seed in seedsGNN:

        print(f"\nSeed: {seed}")

        # data (splitting)
        para_split = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": reserved_family}
        train_set, valid_set, test_set = data_split(para_split, "data2.pt")

        # new addition (referre)  
        test_reserved = [item for item in test_set if any(re.fullmatch(rf"{reserved_family}\d+", part) for part in item[0].split("x"))]
        test_non_reserved = [item for item in test_set if not any(re.fullmatch(rf"{reserved_family}\d+", part) for part in item[0].split("x"))]
        
        # models (erase)
        shutil.rmtree("models", ignore_errors=True)
        os.makedirs("models", exist_ok=True)

        # GNN
        train_models(experiments, train_set, seed=3, model_type=model_type)
        gnn_model = valid(valid_set, save=False)

        # GNN (model para) 
        epochs = gnn_model.epochs
        arch   = (gnn_model.conv1.in_channels, gnn_model.conv1.out_channels, gnn_model.conv2.out_channels)

        # LR, DT, RF 
        X_train, y_train = lr_features(train_set)
        lr_model = LogisticRegression(max_iter=1000)
        lr_model.fit(X_train, y_train)            
        dt_model = DecisionTreeClassifier(max_depth=3, random_state=0)        
        dt_model.fit(X_train, y_train)
        rf_model = RandomForestClassifier(n_estimators=100, random_state=0)
        rf_model.fit(X_train, y_train)

        # scores (BA & AUC) 
        gnn_ba, gnn_auc, lr_ba, lr_auc, dt_ba, dt_auc, rf_ba, rf_auc = compare_gnn_lr_dt_rf(gnn_model, lr_model, dt_model, rf_model, test_set, save=False)
        results.append([gnn_ba, lr_ba, dt_ba, rf_ba, gnn_auc, lr_auc, dt_auc, rf_auc])

        # GNN reserved
        auc_r, cm_r = scores_gnn(gnn_model, test_reserved)
        tn, fp, fn, tp = cm_r.ravel()
        ba_r = 0.5 * (tp / (tp + fn) + tn / (tn + fp)) if (tp + fn) and (tn + fp) else np.nan
        acc_r = (tp + tn) / cm_r.sum()
        results_reserved.append([ba_r, auc_r, acc_r])

        # GNN non-reserved
        auc_n, cm_n = scores_gnn(gnn_model, test_non_reserved)
        tn, fp, fn, tp = cm_n.ravel()
        ba_n = 0.5 * (tp / (tp + fn) + tn / (tn + fp)) if (tp + fn) and (tn + fp) else np.nan
        results_non_reserved.append([ba_n, auc_n])

        #  
        cm_reserved.append(cm_r.ravel())
        cm_non_reserved.append(cm_n.ravel())
        sizes_reserved.append(len(test_reserved))
        sizes_non_reserved.append(len(test_non_reserved))

        # differences (BA) 
        D_lr.append(gnn_ba - lr_ba)
        D_dt.append(gnn_ba - dt_ba)
        D_rf.append(gnn_ba - rf_ba)

        # print 
        print(f"Arch: {arch}, Epochs: {epochs}, GNN BA: {gnn_ba:.4f}, LR BA: {lr_ba:.4f}, DT BA: {dt_ba:.4f}, RF BA: {rf_ba:.4f}")

    
    # Corrected resampled t-test (Nadeau–Bengio approximation)
    significance = {}
    p_values = []
    for name, D in [("LR", D_lr), ("DT", D_dt), ("RF", D_rf)]:
        D = np.asarray(D)
        n = len(D)
        mean = np.mean(D)
        std = np.std(D, ddof=1)

        # Approximate correction for repeated 50/20/30 splits
        correction = 1/n + 0.30/0.70
        se = std * np.sqrt(correction)
        t_stat = mean / se
        p_value = t.sf(t_stat, df=n-1)  # one-sided
        ci = (mean - t.ppf(0.975, n-1) * se,mean + t.ppf(0.975, n-1) * se)
        significance[name] = [mean, ci, p_value]
        p_values.append(p_value)

    # Holm correction for 3 comparisons
    adjusted = multipletests(p_values, method="holm")[1]

    for (name, values), p_adj in zip(significance.items(), adjusted):
        mean, ci, p = values
        print(f"{name}: Difference={mean:.4f}, "
            f"95% CI=({ci[0]:.4f}, {ci[1]:.4f}), "
            f"p={p:.4g}, Holm p={p_adj:.4g}")


    # save (titles) 
    with open("results.txt", "a") as f:
        f.write(f"\n\n{'Reserved family':<18}: {reserved_family}\n")
        f.write(f"{'Model':<18}: {model_type.__name__}\n")
        f.write(f"{'Baselines':<18}: LR, DT, RF\n")
        f.write(f"{'Experiments':<18}: {experiments}\n")
        f.write(f"{'Evaluation':<18}: Multi-seed\n")
        f.write(f"{'Seeds':<18}: {seedsGNN}\n\n")
            
    # save (BAs & AUCs) 
    results = np.array(results)
    with open("results.txt", "a") as f:
        f.write("-" * 108 + "\n")
        f.write(f"{'Seed':<8} {'GNN BA':<12} {'LR BA':<12} {'DT BA':<12} {'RF BA':<12} {'GNN AUC':<12} {'LR AUC':<12} {'DT AUC':<12} {'RF AUC':<12}\n")
        for seed, row in zip(seedsGNN, results): f.write(f"{seed:<8} " + " ".join(f"{x:<12.4f}" for x in row) + "\n")
        f.write("-" * 108 + "\n")
        for name, row in [("Mean", results.mean(axis=0)), ("Std", results.std(axis=0))]:
            f.write(f"{name:<8} " + " ".join(f"{x:<12.4f}" for x in row) + "\n")

    # save corrected significance
    with open("results.txt", "a") as f:
        f.write("\nCorrected Statistical Significance\n")
        f.write(f"{'Baseline':<12}{'Mean Diff':<12}{'CI Lower':<12}{'CI Upper':<12}{'p-value':<15}{'Holm p':<15}\n")
        f.write("-" * 78 + "\n")

        for (name, (mean, ci, p)), p_adj in zip(significance.items(), adjusted):
            f.write(
                f"{name:<12}{mean:<12.4f}"
                f"{ci[0]:<12.4f}{ci[1]:<12.4f}"
                f"{p:<15.6g}{p_adj:<15.6g}\n"
            )

    # reserved & non-reserved
    with open("results.txt", "a") as f:
        for name, values, columns, cms, sizes in [
            ("Reserved", results_reserved, ["BA", "AUC", "Accuracy"], cm_reserved, sizes_reserved),
            ("Non-reserved", results_non_reserved, ["BA", "AUC"], cm_non_reserved, sizes_non_reserved)
        ]:
            arr = np.array(values)
            f.write(f"\n{name} GNN ({len(seedsGNN)} seeds)\n")
            f.write(f"Test groups per seed: {min(sizes)}-{max(sizes)}\n")
            f.write(f"{'Metric':<12}{'Mean':<12}{'Std':<12}\n")
            f.write("-" * 36 + "\n")

            for j, column in enumerate(columns):
                v = arr[:, j]
                if np.all(np.isnan(v)):
                    f.write(f"{column:<12}{'N/A':<12}{'N/A':<12}\n")
                else:
                    f.write(f"{column:<12}{np.nanmean(v):<12.4f}{np.nanstd(v):<12.4f}\n")

            # Confusion matrix order: TN, FP, FN, TP
            cm_arr = np.array(cms)
            for j, label in enumerate(["TN", "FP", "FN", "TP"]):
                f.write(f"{label:<12}{cm_arr[:, j].mean():<12.4f}{cm_arr[:, j].std():<12.4f}\n")

if (0): # LR (new) 
    
    # data 
    seed        = 17  # which seed to choose ? 
    family      = 'A' 
    para_split  = {"ratios": (0.5, 0.2, 0.3), "seed": seed, "reserved_family": family}
    train_set, valid_set, test_set = data_split(para_split, "data2.pt") 

    # model & arch 
    model_type  = GroupGCN 
    dim_input   = train_set[0][2].x.shape[1]
    experiments = [((dim_input, 32, 32), 10, 0.005), ((dim_input, 32, 32), 5, 0.005)]

    # models (erase)
    shutil.rmtree("models", ignore_errors=True)
    os.makedirs("models", exist_ok=True)

    train_models(experiments,train_set, seed=3, model_type=model_type)      # train 
    gnn_model = valid(valid_set)                                            # validation --> best GNN 

    # LR, DT, RF 
    X_train, y_train = lr_features(train_set)
    
    lr_model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
    lr_model.fit(X_train, y_train)
    dt_model = DecisionTreeClassifier(max_depth=3, random_state=0)        
    dt_model.fit(X_train, y_train)
    rf_model = RandomForestClassifier(n_estimators=100, random_state=0)
    rf_model.fit(X_train, y_train)
    compare_gnn_lr_dt_rf(gnn_model, lr_model, dt_model, rf_model, test_set, save=True)




# technical 
# --------------------------------------------------------- 
if (0): # data (statistics) 
    
    # data 
    para_split = {"ratios": (0.5, 0.2, 0.3), "seed": 17, "reserved_family": "S"}
    train_set, valid_set, test_set = data_split(para_split, "data2.pt") 
    
    save_split   (train_set, valid_set, test_set)           # save (valid/train/test)
    save_families_dist(train_set, valid_set, test_set)           # save (groups distribution) 
    save_spliting_content(train_set, valid_set, test_set)

if (0): # duplicates 
    df = pd.read_csv("data1.csv")
    duplicates = df[df.duplicated(subset="group", keep=False)]
    print("Duplicate groups:", duplicates["group"].nunique())
    print(duplicates.sort_values("group").to_string(index=False))

if (0): # extract lines from txt file

    file = "resultsNew.txt" 
    with open(file, "r") as f: lines = f.readlines()

    rows_10 = [
        line for line in lines
        if line.strip().startswith(("S,", "A,"))
        and line.split(",")[4].strip() == "10"
    ]

    with open("results_10.txt", "w") as f:
        f.writelines(rows_10)

if (0): # average

    
    input_file  = "table_huge.txt"
    output_file = "results.txt"

    # read 
    rows = []
    with open(input_file, "r") as f:
        for line in f:
            p = [x.strip() for x in line.split(",")]
            if len(p) == 7 and p[0] in ("S", "A"):
                rows.append({
                    "Family": p[0],
                    "Epochs": int(p[4]),
                    "BA": float(p[5].split("+-")[0]),
                    "AUC": float(p[6].split("+-")[0])
                })

    # write 
    with open(output_file, "a") as f:
        f.write(f"{'Family,':<10}{'Epochs,':<10}{'Mean BA,':<12}{'Mean AUC':<12}\n")
        for family in ["S", "A"]:
            for epochs in [5, 10, 20]:
                values = [r for r in rows if r["Family"] == family and r["Epochs"] == epochs]
                ba = np.mean([r["BA"] for r in values])
                auc = np.mean([r["AUC"] for r in values])
                f.write(f"{family + ',':<10}{str(epochs) + ',':<10}"
                        f"{f'{ba:.4f},':<12}{auc:.4f}\n")

if (0): # combine images  


    def combine_figures(file_S, file_A, output):

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for ax, filename, label in zip(
            axes,
            [file_S, file_A],
            ["(a) S-reserved", "(b) A-reserved"]
        ):
            img = plt.imread(filename)
            ax.imshow(img)
            ax.set_title(label)
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(output, dpi=300, bbox_inches="tight")
        plt.close()


    combine_figures("S_roc_gnn.png", "A_roc_gnn.png",
                    "ROC_combined.png")

    combine_figures("S_score_distributions.png", "A_score_distributions.png",
                    "Scores_combined.png")

    combine_figures("S_learning_curves.png", "A_learning_curves.png",
                    "Learning_combined.png")

winsound.Beep(6000, 100) 




