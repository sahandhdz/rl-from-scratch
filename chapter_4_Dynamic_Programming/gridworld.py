import numpy as np

class GridWorld:
    def __init__(self, shape=(4,4), terminal_states=[0, 15], reward=-1.0):
        self.shape = shape
        self.n_states = shape[0]*shape[1]
        self.n_actions = 4
        self.terminal_states = terminal_states
        self.reward = reward

        self.actions = {
            0: (-1, 0), # up
            1: (0, 1),  # right
            2: (1, 0),  # down
            3: (0, -1) # left
        }

    def state_to_coord(self, s):
        return (s//self.shape[1], s%self.shape[1])

    def coord_to_state(self, x, y):
        return x*self.shape[1] + y

    def step(self, s, a):
        if s in self.terminal_states:
            return s, 0 #no move, no reward

        x, y = self.state_to_coord(s)
        dx, dy = self.actions[a]

        nx, ny = x+dx, y+dy

        if nx<0 or nx>=self.shape[0] or ny<0 or ny>=self.shape[1]:
            return s, self.reward

        next_state = self.coord_to_state(nx, ny)
        return next_state, self.reward

    def transitions(self):
        """returns full transition model p(s,a,s') for DP algorithm"""
        P = np.zeros((self.n_states, self.n_actions, self.n_states))

        for s in range(self.n_states):
            for a in range(self.n_actions):
                ns, _ = self.step(s, a)
                P[s, a, ns] = 1.0 #deterministic policy

        return P