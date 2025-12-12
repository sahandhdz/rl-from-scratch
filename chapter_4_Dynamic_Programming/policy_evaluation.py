import numpy as np

def iterative_policy_evaluation(env, pi = 0.25*np.ones(4), gamma = 1.0, theta = 1e-4):
    V = np.zeros(env.n_states)
    P = env.transitions()

    while True:
        delta = 0
        for s in range(env.n_states):
            v = V[s]
            val = 0
            for a in range(env.n_actions):
                next_state, reward = env.step(s, a)
                val += pi[a]*P[s, a, next_state]*(reward + gamma*V[next_state])
            V[s] = val
            delta = max(delta ,abs(V[s] - v))
        if delta < theta:
            break
    return V