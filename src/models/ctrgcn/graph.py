"""
Graph utilities for CTR-GCN - NTU RGB+D skeleton format.

Based on official implementation:
https://github.com/Uason-Chen/CTR-GCN/blob/main/graph/ntu_rgb_d.py
"""

import numpy as np
import torch


class Graph:
    """
    NTU RGB+D skeleton graph.
    
    25 joints with spatial partitioning strategy.
    """
    
    def __init__(self, labeling_mode='spatial'):
        self.num_node = 25
        self.self_link = [(i, i) for i in range(self.num_node)]
        
        # NTU skeleton connections
        self.inward = [
            (0, 1), (1, 20), (2, 20), (3, 2), (4, 20), (5, 4), (6, 5),
            (7, 6), (8, 20), (9, 8), (10, 9), (11, 10), (12, 0),
            (13, 12), (14, 13), (15, 14), (16, 0), (17, 16), (18, 17),
            (19, 18), (21, 22), (22, 7), (23, 24), (24, 11)
        ]
        self.outward = [(j, i) for (i, j) in self.inward]
        self.neighbor = self.inward + self.outward
        
        self.A = self.get_adjacency_matrix(labeling_mode)
    
    def get_adjacency_matrix(self, labeling_mode='spatial'):
        if labeling_mode == 'spatial':
            A = self.get_spatial_graph(self.num_node, self.self_link, self.inward, self.outward)
        else:
            raise ValueError(f'Unknown labeling mode: {labeling_mode}')
        return torch.tensor(A, dtype=torch.float32)
    
    def get_spatial_graph(self, num_node, self_link, inward, outward):
        """
        Spatial partitioning: 3 subsets
        - Self-connection
        - Centripetal (toward center)
        - Centrifugal (away from center)
        """
        I = self.edge2mat(self_link, num_node)
        In = self.normalize_digraph(self.edge2mat(inward, num_node))
        Out = self.normalize_digraph(self.edge2mat(outward, num_node))
        A = np.stack((I, In, Out))
        return A
    
    def edge2mat(self, link, num_node):
        A = np.zeros((num_node, num_node))
        for i, j in link:
            A[j, i] = 1
        return A
    
    def normalize_digraph(self, A):
        Dl = np.sum(A, 0)
        h, w = A.shape
        Dn = np.zeros((w, w))
        for i in range(w):
            if Dl[i] > 0:
                Dn[i, i] = Dl[i] ** (-1)
        AD = np.dot(A, Dn)
        return AD
